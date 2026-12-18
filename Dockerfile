# Image de la machine GPU « InfiniteTalk » (avatar parlant) : ComfyUI + 4 nœuds + SageAttention 2 (Blackwell).
# AUCUN secret ici : tout arrive par variables d'environnement au démarrage de la machine.
# Les 7 modèles (33 Go) ne sont JAMAIS dans l'image : scripts/setup-prod.sh les télécharge au démarrage.

# BASE : l'image OFFICIELLE de RunPod (PyTorch 2.8, CUDA 12.8, Python 3.12). Ses couches sont souvent déjà sur les
# machines RunPod (docs.runpod.io/pods/templates/create-custom-template : « prefer an official runpod/pytorch base »).
# Avec la base pytorch/pytorch, chaque machine retirait une couche de 4,2 Go depuis ghcr.io : plus de 25 min dans
# certains centres (premier essai réel, 18/12/2026). Les DEUX étages utilisent la même base (même torch pour compiler
# SageAttention et pour l'exécuter).
# ---------- Étage 1 : construction (compilateur CUDA nécessaire pour SageAttention) ----------
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404 AS build

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0

RUN apt-get update \
 && apt-get install -y --no-install-recommends git build-essential ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY scripts/setup-prod.sh /opt/infinitetalk/scripts/setup-prod.sh

# Installe l'environnement seulement (ComfyUI, venv, nœuds, SageAttention, huggingface_hub), sans modèles.
# Le script vérifie lui-même « import sageattention » (noyaux compilés compris) et « import hf_xet » : le build
# échoue au lieu de publier une image cassée.
RUN IT_ENV_ONLY=1 bash /opt/infinitetalk/scripts/setup-prod.sh \
 && rm -rf /workspace/.cache

# ---------- Étage 2 : image finale (même base : ses couches sont déjà sur la machine ; seul /workspace est tiré) ----------
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git ffmpeg aria2 wget curl ca-certificates \
      libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
      gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /workspace /workspace
COPY scripts/ /opt/infinitetalk/scripts/
RUN chmod +x /opt/infinitetalk/scripts/*.sh

# gcc + libc6-dev : Triton (SageAttention) compile un petit module C au premier usage du GPU. Sans compilateur,
# ComfyUI s'arrête au démarrage (« Failed to find C compiler », premier essai réel du 18/12/2026). Le build le vérifie.
# Si une bibliothèque système manque (OpenCV, FFmpeg, SageAttention, hf_xet, compilateur C), le build échoue ICI.
RUN /workspace/venv/bin/python -c "import cv2; print('cv2', cv2.__version__)" \
 && /workspace/venv/bin/python -c "import sageattention, hf_xet; from sageattention import core; assert core.SM80_ENABLED and core.SM89_ENABLED, 'noyaux SageAttention absents'; print('sageattention + hf_xet OK')" \
 && /workspace/venv/bin/python -m py_compile /opt/infinitetalk/scripts/worker.py /opt/infinitetalk/scripts/generate.py \
 && /workspace/venv/bin/python /opt/infinitetalk/scripts/verifier-voix.py \
 && ffprobe -hide_banner -version | head -1 \
 && curl --version | head -1 \
 && ffmpeg -hide_banner -version | head -1 \
 && aria2c --version | head -1 \
 && /workspace/venv/bin/python -c "import os, subprocess, sysconfig, tempfile; d = tempfile.mkdtemp(); f = os.path.join(d, 't.c'); open(f, 'w').write('#include <Python.h>\nint main(void){return 0;}\n'); subprocess.check_call(['gcc', f, '-I', sysconfig.get_paths()['include'], '-o', os.path.join(d, 't')]); print('compilateur C + Python.h OK (Triton)')"

WORKDIR /workspace
# 8189 : journaux seulement (/workspace/logs). ComfyUI (8188) n'écoute que sur 127.0.0.1, jamais exposé.
EXPOSE 8189
CMD ["bash", "/opt/infinitetalk/scripts/boot.sh"]
