# Image de la machine GPU « InfiniteTalk » (avatar parlant) : ComfyUI + 4 nœuds + SageAttention 2 (Blackwell).
# AUCUN secret ici : tout arrive par variables d'environnement au démarrage de la machine.
# Les 7 modèles (33 Go) ne sont JAMAIS dans l'image : scripts/setup-prod.sh les télécharge au démarrage.

# ---------- Étage 1 : construction (compilateur CUDA nécessaire pour SageAttention) ----------
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS build

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends git build-essential ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY scripts/setup-prod.sh /opt/infinitetalk/scripts/setup-prod.sh

# Installe l'environnement seulement (ComfyUI, venv, nœuds, SageAttention, huggingface_hub), sans modèles.
# Le script vérifie lui-même « import sageattention » (noyaux compilés compris) et « import hf_xet » : le build
# échoue au lieu de publier une image cassée.
RUN IT_ENV_ONLY=1 bash /opt/infinitetalk/scripts/setup-prod.sh

# ---------- Étage 2 : image finale (sans compilateur, plus légère) ----------
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git ffmpeg aria2 wget curl ca-certificates \
      libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /workspace /workspace
COPY scripts/ /opt/infinitetalk/scripts/
RUN chmod +x /opt/infinitetalk/scripts/*.sh

# Si une bibliothèque système manque (OpenCV, FFmpeg, SageAttention, hf_xet), le build échoue ICI.
RUN /workspace/venv/bin/python -c "import cv2; print('cv2', cv2.__version__)" \
 && /workspace/venv/bin/python -c "import sageattention, hf_xet; from sageattention import core; assert core.SM80_ENABLED and core.SM89_ENABLED, 'noyaux SageAttention absents'; print('sageattention + hf_xet OK')" \
 && /workspace/venv/bin/python -m py_compile /opt/infinitetalk/scripts/worker.py /opt/infinitetalk/scripts/generate.py \
 && ffprobe -hide_banner -version | head -1 \
 && curl --version | head -1 \
 && ffmpeg -hide_banner -version | head -1 \
 && aria2c --version | head -1

WORKDIR /workspace
# 8189 : journaux seulement (/workspace/logs). ComfyUI (8188) n'écoute que sur 127.0.0.1, jamais exposé.
EXPOSE 8189
CMD ["bash", "/opt/infinitetalk/scripts/boot.sh"]
