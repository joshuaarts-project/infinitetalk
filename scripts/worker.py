#!/usr/bin/env python3
"""Boucle du worker de la machine GPU : demande un travail au serveur, le fabrique (generate.py), dépose le MP4.

Variables reçues (posées par le serveur à la création de la machine ; AUCUNE n'est écrite ici) :
    MASSCONTENT_BASE_URL   adresse publique du serveur
    WORKER_SECRET          le seul secret de la machine (en-tête x-pipeline-secret), jamais affiché
    IDLE_EXIT_SECONDS      600 par défaut : sans travail depuis ce délai → terminate, puis sortie
    HEARTBEAT_SECONDS      45 par défaut : rythme des POST /progress pendant une génération
    POLL_EMPTY_SECONDS     10 par défaut : attente après une réponse vide
    RUNPOD_POD_ID (RunPod) ou NOVITA_WORKER_NAME (Novita) : identifiant de la machine
Aucune clé RunPod, aucun identifiant AWS : les fichiers passent par des URL présignées données par le serveur.

Contrat avec le serveur (POST JSON, en-tête x-pipeline-secret) :
    /api/workers/runpod/claim      {machineId, provider, ramFreeBytes, vramFreeBytes, vramTotalBytes, gpuName}
                                   → 204 / corps vide / {"job": null} = rien ; sinon un travail
                                     {jobId, imageUrl, audioUrl, uploadUrl, width, height} (éventuellement sous "job")
    /api/workers/runpod/progress   {jobId, machineId, framesDone, framesTotal, framesPerMinute, logTail}
    /api/workers/runpod/complete   {jobId, machineId, ok, durationMs, videoDurationSec} ou {…, ok: false, error}
    /api/workers/runpod/terminate  {machineId, reason}
Codes de sortie : 0 = arrêt demandé au serveur ; 1 = arrêt impossible ; 2 = configuration absente.
"""
from __future__ import annotations

import collections
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

# ---------------------------------------------------------------- réglages
LARGEUR, HAUTEUR = 720, 1280
DELAI_GENERATION_S = 7200            # au-delà, generate.py est tué (lui-même abandonne ComfyUI à 5 400 s)
DEPOT_ESSAIS = 4
DEPOT_BUDGET_S = 960                 # 4 essais en 960 s au plus
DEPOT_ATTENTES_S = (0, 30, 90, 240)  # avant chaque essai
TELECHARGEMENT_ESSAIS = 3
LIGNES_JOURNAL = 50
DOSSIER_TRAVAUX = "/workspace/jobs"
GENERATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generate.py")
URL_COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] worker: {message}", flush=True)


def lire_env(nom: str, defaut: str | None = None) -> str | None:
    """Une valeur « REMPLACE_ICI_… » n'est pas remplie : elle compte comme absente."""
    v = (os.environ.get(nom) or "").strip()
    return defaut if not v or v.startswith("REMPLACE_ICI_") else v


def entier_env(nom: str, defaut: int) -> int:
    try:
        return int(lire_env(nom, str(defaut)) or defaut)
    except ValueError:
        return defaut


# ================================================================ logique PURE (testée dans tests/)
def code_a_rejouer(code_http: int | None) -> bool:
    """Rejouer le dépôt : coupure réseau (pas de code), 408, 429, 5xx. Jamais sur un refus net (autres 4xx)."""
    return code_http is None or code_http in (408, 429) or 500 <= code_http <= 599


def plan_depot(attentes=DEPOT_ATTENTES_S, budget=DEPOT_BUDGET_S):
    """Pour chaque essai : (attente avant, durée maximale de l'essai) en restant dans le budget total."""
    plan, ecoule = [], 0.0
    for i, attente in enumerate(attentes):
        ecoule += attente
        reste_attentes = sum(attentes[i + 1:])
        essais_restants = len(attentes) - i
        disponible = budget - ecoule - reste_attentes
        if disponible <= 0:
            break
        duree = disponible / essais_restants if i < len(attentes) - 1 else disponible
        plan.append((attente, max(1.0, duree)))
        ecoule += duree
    return plan


def deposer(fichier: str, url: str, envoyer=None, dormir=time.sleep, horloge=time.monotonic) -> int:
    """Dépose le MP4 par curl PUT sur l'URL présignée, en rejouant ce qui doit l'être. Rend le code HTTP final.
    L'URL (qui porte une signature) n'est jamais écrite dans un journal."""
    envoyer = envoyer or _curl_put
    debut = horloge()
    dernier = None
    for n, (attente, duree) in enumerate(plan_depot(), start=1):
        if attente:
            dormir(attente)
        reste = DEPOT_BUDGET_S - (horloge() - debut)
        if reste <= 0:
            break
        code = envoyer(fichier, url, min(duree, reste))
        dernier = code
        if code is not None and 200 <= code <= 299:
            log(f"dépôt réussi (HTTP {code}, essai {n})")
            return code
        if not code_a_rejouer(code):
            raise RuntimeError(f"dépôt refusé (HTTP {code}) : pas de nouvel essai")
        log(f"dépôt raté (HTTP {code if code is not None else 'coupure réseau'}, essai {n}/{DEPOT_ESSAIS})")
    raise RuntimeError(f"dépôt impossible après {DEPOT_ESSAIS} essais en {DEPOT_BUDGET_S} s (dernier : {dernier})")


def _curl_put(fichier: str, url: str, duree_max: float) -> int | None:
    try:
        r = subprocess.run(["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "-X", "PUT",
                            "--upload-file", fichier, "-H", "Content-Type: video/mp4",
                            "--connect-timeout", "20", "--max-time", str(int(duree_max)), url],
                           capture_output=True, text=True, timeout=duree_max + 30)
    except subprocess.TimeoutExpired:
        return None
    code = r.stdout.strip()
    return int(code) if r.returncode == 0 and code.isdigit() and code != "000" else None


_PROGRESSION_RE = re.compile(r"gen PROGRESSION images=(\d+)/(\d+)")


def lire_progression(lignes) -> tuple[int, int] | None:
    for ligne in reversed(list(lignes)):
        m = _PROGRESSION_RE.search(ligne)
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def rythme_par_minute(faites: int, secondes: float) -> float:
    return round(faites * 60 / secondes, 1) if secondes > 0 else 0.0


def extraire_travail(reponse: dict | None) -> dict | None:
    """Réponse vide / {"job": null} = rien à faire ; sinon le travail (à plat ou sous "job")."""
    if not reponse:
        return None
    t = reponse.get("job", reponse) if isinstance(reponse, dict) else None
    if not isinstance(t, dict) or not t.get("jobId"):
        return None
    return t


def verifier_travail(t: dict) -> None:
    """Un travail incomplet est rendu en échec au serveur (jamais gardé en silence)."""
    for champ in ("imageUrl", "audioUrl", "uploadUrl"):
        if not isinstance(t.get(champ), str) or not t[champ].startswith("https://"):
            raise ValueError(f"{champ} absent ou invalide")


# ================================================================ serveur
class Serveur:
    def __init__(self, base: str, secret: str, machine: str, fournisseur: str):
        self.base, self._secret, self.machine, self.fournisseur = base.rstrip("/"), secret, machine, fournisseur

    def post(self, chemin: str, corps: dict, delai: float = 30) -> tuple[int, dict | None]:
        req = urllib.request.Request(f"{self.base}/api/workers/runpod/{chemin}", data=json.dumps(corps).encode(),
                                     method="POST", headers={"content-type": "application/json", "x-pipeline-secret": self._secret})
        try:
            with urllib.request.urlopen(req, timeout=delai) as r:
                texte = r.read().decode(errors="replace").strip()
                return r.status, (json.loads(texte) if texte.startswith("{") else None)
        except urllib.error.HTTPError as e:
            return e.code, None


# ================================================================ machine
def memoire() -> dict:
    ram = 0
    try:
        with open("/proc/meminfo") as f:
            for ligne in f:
                if ligne.startswith("MemAvailable:"):
                    ram = int(ligne.split()[1]) * 1024
    except OSError:
        pass
    vram_libre = vram_totale = 0
    nom = ""
    try:
        with urllib.request.urlopen(f"{URL_COMFY}/system_stats", timeout=5) as r:
            d = (json.loads(r.read()).get("devices") or [{}])[0]
            vram_libre, vram_totale, nom = int(d.get("vram_free", 0)), int(d.get("vram_total", 0)), str(d.get("name", ""))
    except Exception:
        pass
    return {"ramFreeBytes": ram, "vramFreeBytes": vram_libre, "vramTotalBytes": vram_totale, "gpuName": nom}


def liberer_comfy() -> None:
    """Après CHAQUE travail : ComfyUI décharge les modèles et rend la mémoire."""
    try:
        req = urllib.request.Request(f"{URL_COMFY}/free", data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                     method="POST", headers={"content-type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as e:
        log(f"libération de ComfyUI impossible : {e}")


def telecharger(url: str, cible: str) -> None:
    derniere = None
    for essai in range(1, TELECHARGEMENT_ESSAIS + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(cible, "wb") as f:
                shutil.copyfileobj(r, f, 1024 * 1024)
            if os.path.getsize(cible) > 0:
                return
            derniere = "fichier vide"
        except urllib.error.HTTPError as e:
            if not code_a_rejouer(e.code):
                raise RuntimeError(f"téléchargement refusé (HTTP {e.code})") from e
            derniere = f"HTTP {e.code}"
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            derniere = type(e).__name__
        time.sleep(5 * essai)
    raise RuntimeError(f"téléchargement impossible ({derniere})")


def duree_video(chemin: str) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", chemin],
                                capture_output=True, text=True, timeout=30, check=True).stdout.strip())


def generer(serveur: Serveur, travail: dict, image: str, audio: str, sortie: str, pulsation: int) -> None:
    """Lance generate.py ; un fil à part envoie la progression toutes les `pulsation` secondes."""
    journal: collections.deque[str] = collections.deque(maxlen=LIGNES_JOURNAL)
    proc = subprocess.Popen([sys.executable, GENERATE, "--image", image, "--audio", audio, "--output", sortie,
                             "--width", str(travail.get("width") or LARGEUR), "--height", str(travail.get("height") or HAUTEUR)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    debut = time.monotonic()
    fini = threading.Event()

    def lire():
        for ligne in proc.stdout:  # type: ignore[union-attr]
            ligne = ligne.rstrip()
            journal.append(ligne)
            print(ligne, flush=True)

    def battre():
        while not fini.wait(pulsation):
            p = lire_progression(journal) or (0, 0)
            try:
                serveur.post("progress", {"jobId": travail["jobId"], "machineId": serveur.machine, "framesDone": p[0],
                                          "framesTotal": p[1], "framesPerMinute": rythme_par_minute(p[0], time.monotonic() - debut),
                                          "logTail": list(journal)}, delai=15)
            except Exception as e:
                log(f"progression non envoyée : {type(e).__name__}")

    lecteur = threading.Thread(target=lire, daemon=True)
    pouls = threading.Thread(target=battre, daemon=True)
    lecteur.start()
    pouls.start()
    try:
        code = proc.wait(timeout=DELAI_GENERATION_S)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise RuntimeError(f"génération tuée après {DELAI_GENERATION_S} s")
    finally:
        fini.set()
        lecteur.join(timeout=5)
    if code != 0:
        derniere = next((l for l in reversed(journal) if l.startswith("gen ")), f"code {code}")
        raise RuntimeError(f"génération en échec : {derniere}"[:1500])


def traiter(serveur: Serveur, travail: dict, pulsation: int) -> None:
    job = str(travail["jobId"])
    dossier = os.path.join(DOSSIER_TRAVAUX, re.sub(r"[^A-Za-z0-9_-]", "_", job))
    os.makedirs(dossier, exist_ok=True)
    debut = time.monotonic()
    log(f"travail {job} reçu")
    try:
        verifier_travail(travail)
        image, audio, sortie = (os.path.join(dossier, n) for n in ("image", "audio", "avatar.mp4"))
        telecharger(travail["imageUrl"], image)
        telecharger(travail["audioUrl"], audio)
        generer(serveur, travail, image, audio, sortie, pulsation)
        deposer(sortie, travail["uploadUrl"])
        duree = duree_video(sortie)
        corps = {"jobId": job, "machineId": serveur.machine, "ok": True,
                 "durationMs": int((time.monotonic() - debut) * 1000), "videoDurationSec": round(duree, 3)}
        log(f"travail {job} fini : vidéo de {duree:.2f} s en {corps['durationMs'] / 1000:.0f} s")
    except Exception as e:
        corps = {"jobId": job, "machineId": serveur.machine, "ok": False,
                 "durationMs": int((time.monotonic() - debut) * 1000), "error": str(e)[:2000]}
        log(f"travail {job} en échec : {e}")
    finally:
        liberer_comfy()
        shutil.rmtree(dossier, ignore_errors=True)
    for essai in range(5):
        try:
            code, _ = serveur.post("complete", corps)
            if 200 <= code <= 299:
                return
            log(f"complete refusé (HTTP {code})")
            if not code_a_rejouer(code):
                return
        except Exception as e:
            log(f"complete non envoyé : {type(e).__name__}")
        time.sleep(10 * (essai + 1))


def main() -> int:
    base, secret = lire_env("MASSCONTENT_BASE_URL"), lire_env("WORKER_SECRET")
    if not base or not secret:
        log("MASSCONTENT_BASE_URL ou WORKER_SECRET absent : rien ne peut être fait")
        return 2
    for nom in ("RUNPOD_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        if os.environ.pop(nom, None):
            log(f"{nom} présent dans l'environnement : retiré (cette machine n'en a pas besoin)")
    fournisseur = "runpod" if lire_env("RUNPOD_POD_ID") else ("novita" if lire_env("NOVITA_WORKER_NAME") else "inconnu")
    machine = lire_env("RUNPOD_POD_ID") or lire_env("NOVITA_WORKER_NAME") or socket.gethostname()
    attente_vide = entier_env("POLL_EMPTY_SECONDS", 10)
    pulsation = entier_env("HEARTBEAT_SECONDS", 45)
    inactif_max = entier_env("IDLE_EXIT_SECONDS", 600)
    serveur = Serveur(base, secret, machine, fournisseur)
    log(f"machine {machine} ({fournisseur}) : inactivité max {inactif_max} s, pulsation {pulsation} s")

    dernier_travail = time.monotonic()
    while True:
        if time.monotonic() - dernier_travail >= inactif_max:
            log(f"aucun travail depuis {inactif_max} s : arrêt demandé")
            try:
                code, _ = serveur.post("terminate", {"machineId": machine, "reason": f"inactive depuis {inactif_max} s"})
            except Exception as e:
                log(f"terminate non envoyé : {type(e).__name__}")
                return 1
            if 200 <= code <= 299:
                return 0
            log(f"terminate refusé (HTTP {code})")
            return 1
        try:
            code, rep = serveur.post("claim", {"machineId": machine, "provider": fournisseur, **memoire()})
        except Exception as e:
            log(f"serveur injoignable : {type(e).__name__}")
            time.sleep(attente_vide)
            continue
        if not 200 <= code <= 299:
            log(f"claim refusé (HTTP {code})")
            time.sleep(attente_vide)
            continue
        travail = extraire_travail(rep)
        if not travail:
            time.sleep(attente_vide)
            continue
        traiter(serveur, travail, pulsation)
        dernier_travail = time.monotonic()


if __name__ == "__main__":
    sys.exit(main())
