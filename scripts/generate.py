#!/usr/bin/env python3
"""Fabrique UNE vidéo d'avatar parlant (InfiniteTalk Single) avec ComfyUI, puis la range dans --output.

    python generate.py --image visage.png --audio voix.mp3 --output avatar.mp4 [--width 720 --height 1280]
    python generate.py --video personne.mp4 --audio voix.mp3 --output avatar.mp4     (ESSAI : part d'une vraie vidéo)

Sources lues (versions figées dans setup-prod.sh) : ComfyUI server.py (/prompt, /history, /free, /interrupt,
/system_stats), ComfyUI-WanVideoWrapper (INPUT_TYPES des nœuds et exemple officiel
example_workflows/wanvideo_2_1_14B_I2V_InfiniteTalk_example_03.json, et pour --video
wanvideo_2_1_14B_V2V_InfiniteTalk_example_02.json, boucle multitalk/multitalk_loop.py),
ComfyUI-VideoHelperSuite (VHS_VideoCombine, VHS_LoadVideoPath) et ComfyUI-Frame-Interpolation (RIFE VFI).

Lignes écrites pour le worker (sortie standard) :
    gen PROGRESSION images=<faites>/<total>   toutes les 30 s
    gen DONE in <X>s -> <chemin>              à la fin
    gen REFUS <raison>                        mémoire sous le plancher physique (en moins de 10 s)
Codes de sortie : 0 fait, 2 arguments, 3 refusé (mémoire), 4 erreur ComfyUI, 5 délai dépassé.
Aucun secret ici, aucun accès réseau hors 127.0.0.1 (le worker télécharge et dépose lui-même).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

# ---------------------------------------------------------------- réglages FIXES (seul endroit où ils sont écrits)
FPS = 25
FENETRE = 81                 # images par fenêtre InfiniteTalk
RECOUVREMENT = 9             # images reprises d'une fenêtre à l'autre (motion_frame) → 72 nouvelles par fenêtre
PAS_FENETRE = FENETRE - RECOUVREMENT
MODELE_BASE = "Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors"
MODELE_INFINITETALK = "InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors"
LORA = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
WAV2VEC = "wav2vec2-chinese-base_fp16.safetensors"
ENCODEUR_TEXTE = "umt5-xxl-enc-bf16.safetensors"
VAE = "Wan2_1_VAE_bf16.safetensors"
CLIP_VISION = "clip_vision_h.safetensors"
STEPS = 4                    # moins casse la synchronisation des lèvres
SCHEDULER = "euler"
SHIFT = 3.0
CFG = 1.0                    # LoRA lightx2v « cfg distill » : pas de guidage
AUDIO_SCALE = 1.0
COLORMATCH = "mkl"
# Mode --video (exemple officiel V2V) : la vidéo filmée est bruitée puis reprise à cette étape sur STEPS, au lieu de
# partir de rien. Plus l'étape est haute, plus on garde le film (et moins les lèvres bougent).
VIDEO_ETAPE_DEPART = 2
VIDEO_AUDIO_SCALE = 1.5
PROMPT = "a person calmly speaking to the camera, talking naturally to a friend, realistic, highly detailed face, sharp"
NEGATIF = ("bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
           "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
           "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, "
           "messy background, three legs, many people in the background, walking backwards")  # celui de l'exemple officiel
RIFE_CKPT = "rife47.pth"
CRF = 17

# ---------------------------------------------------------------- mémoire
GO = 1024 ** 3
OCTETS_PAR_IMAGE_PAR_PIXEL = 3 * 4      # une image ComfyUI = float32 RGB
MARGE_RIFE = 1.6
VRAM_PLANCHER = 23 * GO                 # une carte « 24 Go » annonce ~23,5 Go ; en dessous, InfiniteTalk 14B ne tient pas
VRAM_BLOCKSWAP_10 = 30 * GO             # 32 Go (RTX 5090) et plus : 10 blocs déchargés ; sinon 20
RAM_SOCLE = 24 * GO                     # modèle fp8 chargé côté processeur, blocs déchargés, encodeurs
MARGE_IMAGES = 1.6

# ---------------------------------------------------------------- délais (étagés : ComfyUI < worker)
ATTENTE_COMFY_S = 5400                  # le worker, lui, tue ce processus à 7 200 s
INTERVALLE_PROGRESSION_S = 30
URL_COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
DOSSIER_COMFY = os.environ.get("COMFY_DIR", "/workspace/ComfyUI")
JOURNAL_COMFY = os.environ.get("COMFY_LOG", "/workspace/logs/comfyui.log")
SETUP = os.environ.get("IT_SETUP", "/opt/infinitetalk/scripts/setup-prod.sh")


def dire(message: str) -> None:
    print(f"gen {message}", flush=True)


# ================================================================ logique PURE (testée dans tests/)
def images_audio(duree_s: float) -> int:
    """Nombre d'images couvertes par l'audio, à 25 images/s (arrondi au-dessus)."""
    return max(1, math.ceil(round(duree_s * FPS, 6)))


def images_alignees(duree_s: float) -> int:
    """Plus petit 81 + 72k qui couvre l'audio : la dernière fenêtre finit pile sur la dernière image
    (sinon les lèvres décrochent à la fin)."""
    n = images_audio(duree_s)
    if n <= FENETRE:
        return FENETRE
    return FENETRE + PAS_FENETRE * math.ceil((n - FENETRE) / PAS_FENETRE)


def duree_alignee_s(duree_s: float) -> float:
    """Durée de l'audio complété de silence jusqu'à la fin de la dernière fenêtre."""
    return images_alignees(duree_s) / FPS


def octets_images(images: int, largeur: int, hauteur: int) -> int:
    return images * largeur * hauteur * OCTETS_PAR_IMAGE_PAR_PIXEL


def plancher_ram(images: int, largeur: int, hauteur: int, avec_video: bool = False) -> int:
    """Mémoire vive minimale pour générer SANS interpolation (au-dessous : refus immédiat). Une vidéo de départ
    est gardée en mémoire en plus des images produites."""
    return RAM_SOCLE + int(octets_images(images, largeur, hauteur) * (2 if avec_video else 1) * MARGE_IMAGES)


def rife_possible(ram_libre: int, images: int, largeur: int, hauteur: int) -> bool:
    """RIFE x2 seulement si la mémoire libre couvre 3 fois les images du travail (entrée + 2× sortie), marge 1,6."""
    return ram_libre >= 3 * octets_images(images, largeur, hauteur) * MARGE_RIFE


def blocs_a_decharger(vram_totale: int) -> int:
    return 10 if vram_totale >= VRAM_BLOCKSWAP_10 else 20


def attention(capacite: tuple[int, int] | None) -> str:
    """sageattn sur Blackwell (12.x, la seule architecture pour laquelle SageAttention est compilée), sinon sdpa.
    Jamais SageAttention 3 ni torch.compile."""
    return "sageattn" if capacite is not None and capacite[0] == 12 else "sdpa"


def raison_refus(ram_libre: int, vram_totale: int, images: int, largeur: int, hauteur: int, avec_video: bool = False) -> str | None:
    if vram_totale < VRAM_PLANCHER:
        return f"mémoire graphique {vram_totale / GO:.1f} Go < plancher {VRAM_PLANCHER / GO:.0f} Go"
    besoin = plancher_ram(images, largeur, hauteur, avec_video)
    if ram_libre < besoin:
        return f"mémoire vive libre {ram_libre / GO:.1f} Go < plancher {besoin / GO:.1f} Go pour {images} images"
    return None


def refus_video(duree_video_s: float, images: int) -> str | None:
    """La vidéo filmée doit couvrir tout le travail : le moteur répéterait sinon sa dernière image (visage figé)."""
    besoin = images / FPS
    if duree_video_s + 1 / FPS < besoin:
        return f"vidéo de départ trop courte : {duree_video_s:.1f} s pour {besoin:.1f} s à fabriquer"
    return None


_FENETRE_RE = re.compile(r"Sampling audio indices (\d+)-(\d+)")


def images_faites(journal: str, total: int) -> int:
    """Images terminées d'après le journal de ComfyUI : chaque fenêtre écrit « Sampling audio indices A-B » en
    commençant ; tout ce qui précède le début de la dernière fenêtre annoncée est fait."""
    debuts = [int(m.group(1)) for m in _FENETRE_RE.finditer(journal)]
    return min(total, debuts[-1]) if debuts else 0


def graphe_generation(image: str, audio: str, images: int, largeur: int, hauteur: int, vram_totale: int,
                      capacite: tuple[int, int] | None, prefixe: str, graine: int) -> dict:
    """Graphe ComfyUI (format API) InfiniteTalk Single, d'après l'exemple officiel de WanVideoWrapper."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image}},
        "2": {"class_type": "LoadAudio", "inputs": {"audio": audio}},
        "3": {"class_type": "WanVideoVAELoader", "inputs": {"model_name": VAE, "precision": "bf16"}},
        "4": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION}},
        "5": {"class_type": "WanVideoClipVisionEncode", "inputs": {
            "clip_vision": ["4", 0], "image_1": ["1", 0], "strength_1": 1.0, "strength_2": 1.0, "crop": "center",
            "combine_embeds": "average", "force_offload": True, "tiles": 0, "ratio": 0.5}},
        "6": {"class_type": "Wav2VecModelLoader", "inputs": {"model": WAV2VEC, "base_precision": "fp16", "load_device": "main_device"}},
        "7": {"class_type": "MultiTalkWav2VecEmbeds", "inputs": {
            "wav2vec_model": ["6", 0], "audio_1": ["2", 0], "normalize_loudness": True, "num_frames": images,
            "fps": float(FPS), "audio_scale": AUDIO_SCALE, "audio_cfg_scale": 1.0, "multi_audio_type": "para"}},
        "8": {"class_type": "MultiTalkModelLoader", "inputs": {"model": MODELE_INFINITETALK}},
        "9": {"class_type": "WanVideoLoraSelect", "inputs": {"lora": LORA, "strength": 1.0, "low_mem_load": False, "merge_loras": False}},
        "10": {"class_type": "WanVideoBlockSwap", "inputs": {
            "blocks_to_swap": blocs_a_decharger(vram_totale), "offload_img_emb": False, "offload_txt_emb": False,
            "use_non_blocking": True, "vace_blocks_to_swap": 0, "prefetch_blocks": 1, "block_swap_debug": False}},
        "11": {"class_type": "WanVideoModelLoader", "inputs": {
            "model": MODELE_BASE, "base_precision": "bf16", "quantization": "disabled", "load_device": "offload_device",
            "attention_mode": attention(capacite), "block_swap_args": ["10", 0], "lora": ["9", 0], "multitalk_model": ["8", 0]}},
        "12": {"class_type": "WanVideoTextEncodeCached", "inputs": {
            "model_name": ENCODEUR_TEXTE, "precision": "bf16", "positive_prompt": PROMPT, "negative_prompt": NEGATIF,
            "quantization": "disabled", "use_disk_cache": True, "device": "gpu"}},
        "13": {"class_type": "WanVideoImageToVideoMultiTalk", "inputs": {
            "vae": ["3", 0], "width": largeur, "height": hauteur, "frame_window_size": FENETRE, "motion_frame": RECOUVREMENT,
            "force_offload": False, "colormatch": COLORMATCH, "start_image": ["1", 0], "tiled_vae": False,
            "clip_embeds": ["5", 0], "mode": "infinitetalk", "output_path": ""}},
        "14": {"class_type": "WanVideoSampler", "inputs": {
            "model": ["11", 0], "image_embeds": ["13", 0], "text_embeds": ["12", 0], "multitalk_embeds": ["7", 0],
            "steps": STEPS, "cfg": CFG, "shift": SHIFT, "seed": graine, "force_offload": True, "scheduler": SCHEDULER,
            "riflex_freq_index": 0, "denoise_strength": 1.0, "batched_cfg": False, "rope_function": "comfy",
            "start_step": 0, "end_step": -1, "add_noise_to_samples": False}},
        "15": {"class_type": "WanVideoPassImagesFromSamples", "inputs": {"samples": ["14", 0]}},
        "16": {"class_type": "VHS_VideoCombine", "inputs": {
            "images": ["15", 0], "audio": ["7", 1], "frame_rate": FPS, "loop_count": 0, "filename_prefix": prefixe,
            "format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": CRF, "save_metadata": False, "trim_to_audio": False,
            "pingpong": False, "save_output": True}},
    }


def graphe_depuis_video(graphe: dict, video: str, etape_depart: int = VIDEO_ETAPE_DEPART, audio_scale: float = VIDEO_AUDIO_SCALE) -> dict:
    """Le même graphe, qui part d'une VRAIE vidéo (déjà au bon format et à la bonne longueur) : ses images sont encodées
    puis données au générateur, qui ne refait que les dernières étapes. L'image de référence reste la 1re de la vidéo."""
    if not 0 < etape_depart < STEPS:
        raise ValueError(f"étape de départ {etape_depart} hors de 1..{STEPS - 1}")
    g = {cle: {**n, "inputs": dict(n["inputs"])} for cle, n in graphe.items()}
    g["17"] = {"class_type": "VHS_LoadVideoPath", "inputs": {
        "video": video, "force_rate": 0, "custom_width": 0, "custom_height": 0, "frame_load_cap": 0,
        "skip_first_frames": 0, "select_every_nth": 1}}
    g["18"] = {"class_type": "WanVideoEncode", "inputs": {
        "vae": ["3", 0], "image": ["17", 0], "enable_vae_tiling": False, "tile_x": 272, "tile_y": 272,
        "tile_stride_x": 144, "tile_stride_y": 128, "noise_aug_strength": 0.0, "latent_strength": 1.0}}
    g["14"]["inputs"].update({"samples": ["18", 0], "start_step": etape_depart, "add_noise_to_samples": True})
    g["7"]["inputs"]["audio_scale"] = audio_scale
    return g


def graphe_rife(video: str, prefixe: str) -> dict:
    """Interpolation RIFE x2 (25 → 50 images/s) de la vidéo déjà faite, son compris."""
    return {
        "1": {"class_type": "VHS_LoadVideoPath", "inputs": {
            "video": video, "force_rate": 0, "custom_width": 0, "custom_height": 0, "frame_load_cap": 0,
            "skip_first_frames": 0, "select_every_nth": 1}},
        "2": {"class_type": "RIFE VFI", "inputs": {
            "ckpt_name": RIFE_CKPT, "frames": ["1", 0], "clear_cache_after_n_frames": 10, "multiplier": 2,
            "fast_mode": True, "ensemble": True, "scale_factor": 1.0, "dtype": "float32", "torch_compile": False, "batch_size": 1}},
        "3": {"class_type": "VHS_VideoCombine", "inputs": {
            "images": ["2", 0], "audio": ["1", 2], "frame_rate": FPS * 2, "loop_count": 0, "filename_prefix": prefixe,
            "format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": CRF, "save_metadata": False, "trim_to_audio": False,
            "pingpong": False, "save_output": True}},
    }


# ================================================================ ComfyUI
class MoteurTombe(Exception):
    """ComfyUI ne répond plus (processus tué, mémoire saturée…)."""


class ErreurComfy(Exception):
    pass


def http_json(methode: str, chemin: str, corps: dict | None = None, delai: float = 10) -> dict:
    donnees = json.dumps(corps).encode() if corps is not None else None
    req = urllib.request.Request(URL_COMFY + chemin, data=donnees, method=methode, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=delai) as r:
            texte = r.read().decode() or "{}"
            return json.loads(texte) if texte.strip().startswith(("{", "[")) else {}
    except urllib.error.HTTPError as e:
        raise ErreurComfy(f"ComfyUI {chemin} : HTTP {e.code} {e.read().decode(errors='replace')[:2000]}") from e
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
        raise MoteurTombe(f"ComfyUI ne répond pas ({chemin}) : {e}") from e


def stats() -> tuple[int, int, tuple[int, int] | None]:
    """(mémoire vive libre, mémoire graphique totale, capacité de calcul de la carte)."""
    s = http_json("GET", "/system_stats", delai=5)
    ram = _meminfo_disponible() or int(s.get("system", {}).get("ram_free", 0))
    appareils = s.get("devices") or [{}]
    vram = int(appareils[0].get("vram_total", 0))
    return ram, vram, _capacite()


def _meminfo_disponible() -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for ligne in f:
                if ligne.startswith("MemAvailable:"):
                    return int(ligne.split()[1]) * 1024
    except OSError:
        return None
    return None


def _capacite() -> tuple[int, int] | None:
    try:
        sortie = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        majeur, mineur = sortie[0].strip().split(".")
        return int(majeur), int(mineur)
    except Exception:
        return None


def relancer_comfy() -> None:
    """ComfyUI est tombé : setup-prod.sh (idempotent) le redémarre sans rien retélécharger."""
    dire("ComfyUI tombé : redémarrage")
    subprocess.run(["bash", SETUP], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900, check=False)


def taille_journal() -> int:
    try:
        return os.path.getsize(JOURNAL_COMFY)
    except OSError:
        return 0


def lire_journal(depuis: int) -> str:
    try:
        with open(JOURNAL_COMFY, "rb") as f:
            f.seek(depuis)
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def executer(graphe: dict, echeance: float, total: int | None, debut_journal: int) -> dict:
    """Soumet un graphe et attend sa fin ; rend les sorties. Écrit la progression toutes les 30 s."""
    rep = http_json("POST", "/prompt", {"prompt": graphe, "client_id": "infinitetalk-worker"}, delai=60)
    if rep.get("node_errors"):
        raise ErreurComfy(f"graphe refusé : {json.dumps(rep['node_errors'])[:2000]}")
    pid = rep["prompt_id"]
    prochaine = time.monotonic()
    while True:
        if time.monotonic() > echeance:
            try:
                http_json("POST", "/interrupt", {})
                http_json("POST", "/queue", {"clear": True})
            except Exception:
                pass
            raise TimeoutError(f"ComfyUI n'a pas fini en {ATTENTE_COMFY_S} s")
        if total is not None and time.monotonic() >= prochaine:
            dire(f"PROGRESSION images={images_faites(lire_journal(debut_journal), total)}/{total}")
            prochaine += INTERVALLE_PROGRESSION_S
        histo = http_json("GET", f"/history/{pid}", delai=10).get(pid)
        if histo and histo.get("status", {}).get("completed") is not None:
            statut = histo["status"]
            if statut.get("status_str") == "error":
                messages = [m[1] for m in statut.get("messages", []) if m and m[0] == "execution_error"]
                detail = messages[0] if messages else {}
                raise ErreurComfy(f"échec dans {detail.get('node_type', '?')} : {str(detail.get('exception_message', ''))[:1500]}")
            if statut.get("completed"):
                return histo.get("outputs", {})
        time.sleep(2)


def video_sortie(sorties: dict, noeud: str) -> str:
    try:
        return sorties[noeud]["gifs"][0]["fullpath"]
    except (KeyError, IndexError, TypeError) as e:
        raise ErreurComfy(f"aucune vidéo produite par le nœud {noeud}") from e


# ================================================================ préparation des fichiers
def duree_audio(chemin: str) -> float:
    sortie = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", chemin],
                            capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    return float(sortie)


def completer_audio(source: str, cible: str, duree_s: float) -> None:
    """Audio complété de silence jusqu'à la fin de la dernière fenêtre (WAV, rien n'est coupé)."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", source, "-af", f"apad=whole_dur={duree_s:.3f}",
                    "-c:a", "pcm_s16le", cible], check=True, timeout=120)


def preparer_image(source: str, cible: str, largeur: int, hauteur: int) -> None:
    """Recadrage centré au format exact (720×1280) : couvre tout le cadre, sans bandes."""
    from PIL import Image, ImageOps
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        ImageOps.fit(im, (largeur, hauteur), method=Image.LANCZOS, centering=(0.5, 0.5)).save(cible)


def preparer_video(source: str, cible: str, premiere_image: str, images: int, largeur: int, hauteur: int) -> None:
    """Vidéo filmée → 25 images/s, format exact (recadrage centré, sans bandes), exactement `images` images, sans son ;
    et sa première image, qui sert de visage de référence. La rotation du téléphone est appliquée par ffmpeg."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", source, "-map", "0:v:0", "-an", "-vf",
                    f"fps={FPS},scale={largeur}:{hauteur}:force_original_aspect_ratio=increase:flags=lanczos,"
                    f"crop={largeur}:{hauteur},setsar=1", "-frames:v", str(images), "-c:v", "libx264", "-preset", "fast",
                    "-crf", "10", "-pix_fmt", "yuv420p", cible], check=True, timeout=600)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", cible, "-frames:v", "1", premiere_image], check=True, timeout=60)


# ================================================================ programme
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    depart = p.add_mutually_exclusive_group(required=True)
    depart.add_argument("--image")
    depart.add_argument("--video", help="vraie vidéo d'une personne (essai)")
    p.add_argument("--video-start-step", type=int, default=VIDEO_ETAPE_DEPART, choices=range(1, STEPS))
    p.add_argument("--video-audio-scale", type=float, default=VIDEO_AUDIO_SCALE)
    p.add_argument("--audio", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--height", type=int, default=1280)
    a = p.parse_args(argv)
    if a.width % 16 or a.height % 16:
        dire(f"REFUS dimensions {a.width}x{a.height} non multiples de 16")
        return 2

    debut = time.monotonic()
    echeance = debut + ATTENTE_COMFY_S
    duree = duree_audio(a.audio)
    total = images_alignees(duree)

    if a.video:
        refus = refus_video(duree_audio(a.video), total)
        if refus:
            dire(f"REFUS {refus}")
            return 2

    # Refus rapide (< 10 s) si la machine ne peut physiquement pas faire ce travail.
    ram, vram, capacite = stats()
    refus = raison_refus(ram, vram, total, a.width, a.height, bool(a.video))
    if refus:
        dire(f"REFUS {refus}")
        return 3
    dire(f"travail : audio {duree:.2f} s → {total} images ({total / FPS:.2f} s), {a.width}x{a.height}, "
         f"attention {attention(capacite)}, blockswap {blocs_a_decharger(vram)}, RAM libre {ram / GO:.0f} Go, VRAM {vram / GO:.0f} Go")

    jeton = uuid.uuid4().hex[:12]
    entree = os.path.join(DOSSIER_COMFY, "input")
    os.makedirs(entree, exist_ok=True)
    nom_image, nom_audio = f"it-{jeton}.png", f"it-{jeton}.wav"
    chemin_video = os.path.join(entree, f"it-{jeton}-depart.mp4")
    if a.video:
        preparer_video(a.video, chemin_video, os.path.join(entree, nom_image), total, a.width, a.height)
        dire(f"départ : vraie vidéo, reprise à l'étape {a.video_start_step}/{STEPS}, force de la voix {a.video_audio_scale}")
    else:
        preparer_image(a.image, os.path.join(entree, nom_image), a.width, a.height)
    completer_audio(a.audio, os.path.join(entree, nom_audio), duree_alignee_s(duree))
    produits: list[str] = []
    try:
        graphe = graphe_generation(nom_image, nom_audio, total, a.width, a.height, vram, capacite,
                                   f"it-{jeton}", random.randint(0, 2**32 - 1))
        if a.video:
            graphe = graphe_depuis_video(graphe, chemin_video, a.video_start_step, a.video_audio_scale)
        try:
            sorties = executer(graphe, echeance, total, taille_journal())
        except MoteurTombe:
            relancer_comfy()
            raise
        video25 = video_sortie(sorties, "16")
        produits.append(video25)
        dire(f"PROGRESSION images={total}/{total}")
        finale = video25

        # Interpolation RIFE x2, seulement si la mémoire libre (mesurée APRÈS la génération, modèles déchargés)
        # couvre 3 fois les images. Si le moteur tombe pendant elle, on garde la vidéo 25 images/s déjà faite :
        # c'est exactement « le même travail sans interpolation », sans tout regénérer.
        try:
            http_json("POST", "/free", {"unload_models": True, "free_memory": True})
            time.sleep(3)
            ram_apres = _meminfo_disponible() or ram
        except MoteurTombe:
            ram_apres = 0
        if rife_possible(ram_apres, total, a.width, a.height):
            dire(f"interpolation RIFE x2 (RAM libre {ram_apres / GO:.0f} Go)")
            try:
                video50 = video_sortie(executer(graphe_rife(video25, f"it-{jeton}-50"), echeance, None, taille_journal()), "3")
                produits.append(video50)
                finale = video50
            except MoteurTombe as e:
                dire(f"moteur tombé pendant l'interpolation ({e}) : vidéo gardée sans interpolation (25 images/s)")
                relancer_comfy()
            except ErreurComfy as e:
                dire(f"interpolation impossible ({e}) : vidéo gardée sans interpolation (25 images/s)")
        else:
            dire(f"sans interpolation : RAM libre {ram_apres / GO:.0f} Go < 3 × images × {MARGE_RIFE}")

        os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
        shutil.copyfile(finale, a.output)
        dire(f"DONE in {time.monotonic() - debut:.0f}s -> {a.output}")
        return 0
    except TimeoutError as e:
        dire(f"ÉCHEC {e}")
        return 5
    except (ErreurComfy, MoteurTombe) as e:
        dire(f"ÉCHEC {e}")
        return 4
    finally:
        for f in [os.path.join(entree, nom_image), os.path.join(entree, nom_audio), chemin_video, *produits]:
            try:
                os.remove(f)
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
