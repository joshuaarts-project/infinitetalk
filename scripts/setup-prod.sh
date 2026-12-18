#!/usr/bin/env bash
# Prépare la machine GPU InfiniteTalk. IDEMPOTENT : chaque étape déjà faite est sautée, on peut le relancer.
#   IT_ENV_ONLY=1 (au build de l'image) : environnement seulement (ComfyUI, venv, nœuds, SageAttention, hf).
#   sinon (au démarrage de la machine)  : environnement si absent, puis les 7 modèles, puis ComfyUI (127.0.0.1:8188).
# AUCUN secret ici. HF_TOKEN (facultatif, lecture) arrive par variable d'environnement et n'est jamais affiché.
set -Eeuo pipefail

IT_ENV_ONLY="${IT_ENV_ONLY:-0}"
WS=/workspace
COMFY="$WS/ComfyUI"
VENV="$WS/venv"
LOGS="$WS/logs"
ETAPES="$VENV/.etapes-it"      # témoins des étapes faites (une étape = un fichier)
PY="$VENV/bin/python"
PORT_COMFY=8188
ATTENTE_COMFY_S="${ATTENTE_COMFY_S:-600}"

# Versions FIGÉES (commit exact) : une mise à jour d'un nœud ne peut pas casser la production sans qu'on le décide.
# Pour mettre à jour : changer le commit ici (l'image se reconstruit seule).
COMFYUI="https://github.com/comfyanonymous/ComfyUI c6350a836ef6d76b9456adc068da868fcbb69a97"
NOEUDS=(
  "ComfyUI-WanVideoWrapper https://github.com/kijai/ComfyUI-WanVideoWrapper a7439db30bed0c5b5fa437d77ae8a7bb220dfd00"
  "ComfyUI-KJNodes https://github.com/kijai/ComfyUI-KJNodes 01cec8f4519e35fdbd4f3e40c8e72bcf3fe692db"
  "ComfyUI-VideoHelperSuite https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite 079c7abc852394afeec2f516696b13372e23fb35"
  "ComfyUI-Frame-Interpolation https://github.com/Fannovel16/ComfyUI-Frame-Interpolation 1dc610da0a3785753c8746eea1ffda77db1b2665"
)
SAGEATTENTION="https://github.com/thu-ml/SageAttention eed55afe8c3213a2e32a7d6aec150fd79d6e49f5"
SAGE_ARCH="12.0"               # cartes Blackwell (RTX 5090, RTX PRO)

# Les 7 modèles (33 Go) : dépôt Hugging Face | fichier | dossier sous ComfyUI/models | taille plancher (octets).
# Un fichier n'est « présent » que SANS .aria2 à côté ET au-dessus de son plancher (aria2c réserve la taille finale
# dès le début : la taille seule ne prouve rien).
GO=1000000000; MO=1000000
MODELES=(
  "Kijai/WanVideo_comfy_fp8_scaled|I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors|diffusion_models|$((14*GO))"
  "Kijai/WanVideo_comfy_fp8_scaled|InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors|diffusion_models/InfiniteTalk|$((1*GO))"
  "Kijai/wav2vec2_safetensors|wav2vec2-chinese-base_fp16.safetensors|wav2vec2|$((100*MO))"
  "Kijai/WanVideo_comfy|umt5-xxl-enc-bf16.safetensors|text_encoders|$((5*GO))"
  "Kijai/WanVideo_comfy|Wan2_1_VAE_bf16.safetensors|vae|$((100*MO))"
  "Comfy-Org/Wan_2.1_ComfyUI_repackaged|split_files/clip_vision/clip_vision_h.safetensors|clip_vision|$((1*GO))"
  "Kijai/WanVideo_comfy|Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors|loras|$((100*MO))"
)

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] setup: $*"; }
echec() { log "ÉCHEC : $*"; exit 1; }
trap 'echec "ligne $LINENO : « $BASH_COMMAND » a échoué"' ERR

# Une valeur « REMPLACE_ICI_… » n'est pas remplie : on la traite comme absente.
if [[ "${HF_TOKEN:-}" == REMPLACE_ICI_* || -z "${HF_TOKEN:-}" ]]; then unset HF_TOKEN; fi

mkdir -p "$LOGS"
fait() { [[ -f "$ETAPES/$1" ]]; }
noter_fait() { mkdir -p "$ETAPES" && touch "$ETAPES/$1"; }
TRANSFORMERS_VERSION="4.57.6"
pip_venv() { "$PY" -m pip install --constraint "$ETAPES/contraintes-torch.txt" "$@"; }

# Dépôt git à un commit exact ; ne refait rien s'il y est déjà.
git_au_commit() {
  local url="$1" commit="$2" dossier="$3"
  if [[ -d "$dossier/.git" ]] && [[ "$(git -C "$dossier" rev-parse HEAD 2>/dev/null)" == "$commit" ]]; then
    log "déjà là : $(basename "$dossier") @ ${commit:0:7}"; return 0
  fi
  if [[ ! -d "$dossier/.git" ]]; then
    rm -rf "$dossier"
    git clone --quiet --filter=blob:none "$url" "$dossier"
  fi
  git -C "$dossier" fetch --quiet origin "$commit" 2>/dev/null || git -C "$dossier" fetch --quiet origin
  git -C "$dossier" checkout --quiet --force "$commit"
  log "installé : $(basename "$dossier") @ ${commit:0:7}"
}

# ---------------------------------------------------------------- environnement
installer_environnement() {
  command -v git >/dev/null || echec "git absent"
  local pybase; pybase="$(command -v python3 || command -v python)"

  # 1. venv qui voit le torch de l'image (--system-site-packages) : torch n'est JAMAIS réinstallé.
  if [[ ! -x "$PY" ]]; then
    "$pybase" -m venv --system-site-packages "$VENV"
    log "venv créé ($("$PY" --version))"
  fi
  mkdir -p "$ETAPES"
  # Contrainte : torch, torchvision, torchaudio, triton restent ceux de l'image (sinon pip pourrait les remplacer).
  "$pybase" -m pip list --format=freeze 2>/dev/null | grep -E -i '^(torch|torchvision|torchaudio|triton)==' > "$ETAPES/contraintes-torch.txt" || true
  grep -q -i '^torch==' "$ETAPES/contraintes-torch.txt" || echec "torch introuvable dans l'image de base"
  # transformers reste en série 4 : en série 5, le modèle de voix d'InfiniteTalk (MultiTalkWav2VecEmbeds) rend des
  # états cachés vides et toute génération échoue (premier essai réel, 18/12/2026). Vérifié au build (verifier-voix.py).
  echo "transformers==$TRANSFORMERS_VERSION" >> "$ETAPES/contraintes-torch.txt"
  fait "outils" || { pip_venv --upgrade pip wheel ninja packaging && noter_fait "outils"; }

  # 2. ComfyUI.
  read -r url commit <<<"$COMFYUI"
  git_au_commit "$url" "$commit" "$COMFY"
  if ! fait "comfyui-$commit"; then
    pip_venv -r "$COMFY/requirements.txt"
    noter_fait "comfyui-$commit"
  fi

  # 3. Les 4 nœuds, avec leurs requirements.
  local ligne nom
  for ligne in "${NOEUDS[@]}"; do
    read -r nom url commit <<<"$ligne"
    git_au_commit "$url" "$commit" "$COMFY/custom_nodes/$nom"
    if ! fait "$nom-$commit"; then
      if [[ "$nom" == "ComfyUI-Frame-Interpolation" ]]; then
        # Leur install.py fait : requirements-no-cupy.txt puis cupy pour CUDA 12.
        pip_venv -r "$COMFY/custom_nodes/$nom/requirements-no-cupy.txt"
        pip_venv cupy-cuda12x
      else
        pip_venv -r "$COMFY/custom_nodes/$nom/requirements.txt"
      fi
      noter_fait "$nom-$commit"
    fi
  done

  # 4. OpenCV : les nœuds demandent 3 variantes qui écrasent le même module cv2 ; on n'en garde qu'UNE, la plus
  #    complète sans écran (contrib + headless).
  if ! fait "opencv-unique"; then
    "$PY" -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless >/dev/null 2>&1 || true
    pip_venv opencv-contrib-python-headless
    noter_fait "opencv-unique"
  fi

  # 5. huggingface_hub (avec hf_xet) pour le repli des téléchargements.
  if ! fait "huggingface-hub"; then
    pip_venv "huggingface_hub[cli,hf_xet]>=0.32"
    noter_fait "huggingface-hub"
  fi

  # 6. SageAttention 2, compilée pour Blackwell (12.0). Sans GPU au build : TORCH_CUDA_ARCH_LIST suffit (setup.py).
  read -r url commit <<<"$SAGEATTENTION"
  if ! fait "sageattention-$commit-$SAGE_ARCH"; then
    command -v nvcc >/dev/null || echec "SageAttention doit être compilée et nvcc est absent : elle se construit dans l'image (étage build), pas sur la machine"
    local src=/tmp/SageAttention
    git_au_commit "$url" "$commit" "$src"
    (cd "$src" && TORCH_CUDA_ARCH_LIST="$SAGE_ARCH" MAX_JOBS="${MAX_JOBS:-4}" "$PY" -m pip install --no-build-isolation --constraint "$ETAPES/contraintes-torch.txt" .)
    rm -rf "$src"
    noter_fait "sageattention-$commit-$SAGE_ARCH"
  fi

  # 7. Vérifications : si l'une échoue, le build échoue (jamais d'image cassée publiée).
  "$PY" - <<'PYEOF'
import sys, torch
assert torch.__file__.startswith(sys.base_prefix), f"torch a été réinstallé dans le venv : {torch.__file__}"
import sageattention
from sageattention import core
assert core.SM80_ENABLED and core.SM89_ENABLED, "noyaux CUDA de SageAttention absents"
import hf_xet, huggingface_hub
print(f"vérifié : torch {torch.__version__} (cuda {torch.version.cuda}), sageattention OK, hf_xet OK, huggingface_hub {huggingface_hub.__version__}")
PYEOF
  log "environnement prêt"
}

# ---------------------------------------------------------------- modèles
taille() { stat -c %s "$1" 2>/dev/null || echo 0; }
present() { local f="$1" plancher="$2"; [[ -f "$f" && ! -e "$f.aria2" ]] && (( $(taille "$f") > plancher )); }

telecharger_modele() {
  local depot="$1" fichier="$2" sousdossier="$3" plancher="$4"
  local dossier="$COMFY/models/$sousdossier" nom; nom="$(basename "$fichier")"
  local cible="$dossier/$nom"
  mkdir -p "$dossier"
  if present "$cible" "$plancher"; then log "déjà là : $sousdossier/$nom ($(( $(taille "$cible") / MO )) Mo)"; return 0; fi
  # Fichier tronqué sans .aria2 : on ne peut pas le reprendre, on le refait.
  if [[ -f "$cible" && ! -e "$cible.aria2" ]]; then log "incomplet, refait : $sousdossier/$nom"; rm -f "$cible"; fi

  log "téléchargement : $depot/$fichier → $sousdossier/"
  if aria2c -x16 -s16 -c --auto-file-renaming=false --allow-overwrite=true --max-tries=5 --retry-wait=10 \
       --console-log-level=warn --summary-interval=60 --download-result=hide \
       -d "$dossier" -o "$nom" "https://huggingface.co/$depot/resolve/main/$fichier" \
     && present "$cible" "$plancher"; then
    log "ok (aria2c) : $sousdossier/$nom ($(( $(taille "$cible") / MO )) Mo)"; return 0
  fi

  # Repli : huggingface_hub, authentifié par HF_TOKEN s'il est fourni (lu dans l'environnement, jamais affiché).
  log "repli huggingface_hub : $depot/$fichier"
  rm -f "$cible" "$cible.aria2"
  local transit="$WS/.transit-hf"
  mkdir -p "$transit"
  "$PY" - "$depot" "$fichier" "$transit" "$cible" <<'PYEOF'
import os, shutil, sys
from huggingface_hub import hf_hub_download
depot, fichier, transit, cible = sys.argv[1:5]
chemin = hf_hub_download(repo_id=depot, filename=fichier, local_dir=transit)  # HF_TOKEN lu dans l'environnement
shutil.move(chemin, cible)
PYEOF
  rm -rf "$transit"
  present "$cible" "$plancher" || echec "modèle incomplet après repli : $sousdossier/$nom ($(taille "$cible") octets)"
  log "ok (huggingface_hub) : $sousdossier/$nom ($(( $(taille "$cible") / MO )) Mo)"
}

telecharger_modeles() {
  local libre; libre=$(( $(df --output=avail -B1 "$WS" | tail -1) / GO ))
  log "place libre sur $WS : $libre Go (il en faut environ 34 pour les modèles)"
  local ligne depot fichier sousdossier plancher
  for ligne in "${MODELES[@]}"; do
    IFS='|' read -r depot fichier sousdossier plancher <<<"$ligne"
    telecharger_modele "$depot" "$fichier" "$sousdossier" "$plancher"
  done
  log "les 7 modèles sont présents"
}

# ---------------------------------------------------------------- ComfyUI
comfy_repond() { curl -sf --max-time 5 "http://127.0.0.1:$PORT_COMFY/system_stats" >/dev/null; }

demarrer_comfyui() {
  if comfy_repond; then log "ComfyUI répond déjà sur 127.0.0.1:$PORT_COMFY"; return 0; fi
  log "démarrage de ComfyUI (127.0.0.1:$PORT_COMFY, jamais exposé ; journal : logs/comfyui.log)"
  cd "$COMFY"
  setsid nohup "$PY" main.py --listen 127.0.0.1 --port "$PORT_COMFY" --disable-auto-launch >>"$LOGS/comfyui.log" 2>&1 < /dev/null &
  local pid=$! debut=$SECONDS
  echo "$pid" > "$LOGS/comfyui.pid"
  until comfy_repond; do
    kill -0 "$pid" 2>/dev/null || { tail -n 40 "$LOGS/comfyui.log" || true; echec "ComfyUI s'est arrêté au démarrage (voir logs/comfyui.log)"; }
    (( SECONDS - debut < ATTENTE_COMFY_S )) || { tail -n 40 "$LOGS/comfyui.log" || true; echec "ComfyUI ne répond pas après $ATTENTE_COMFY_S s"; }
    sleep 3
  done
  log "ComfyUI prêt en $(( SECONDS - debut )) s (pid $pid)"
}

# ---------------------------------------------------------------- programme
installer_environnement
if [[ "$IT_ENV_ONLY" == "1" ]]; then
  log "IT_ENV_ONLY=1 : environnement seulement (ni modèles, ni ComfyUI)"
  exit 0
fi
telecharger_modeles
demarrer_comfyui
log "machine prête"
