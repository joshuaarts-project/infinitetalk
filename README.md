# infinitetalk

Image de la machine GPU qui fabrique les avatars parlants (InfiniteTalk sur ComfyUI) de mass content.

**Aucun secret dans ce dépôt** : tout arrive par variables d'environnement au démarrage de la machine
(`SERVER_URL`, `WORKER_SECRET`, `HF_TOKEN` facultatif).

- `Dockerfile` : deux étages. Le premier (PyTorch 2.7.1, CUDA 12.8, *devel*) installe ComfyUI, le venv, les 4 nœuds
  et compile SageAttention 2 pour les cartes Blackwell (12.0). Le second (*runtime*) ne garde que le résultat.
- `scripts/setup-prod.sh` : idempotent. Au build (`IT_ENV_ONLY=1`), l'environnement seulement. Au démarrage,
  les 7 modèles (33 Go, jamais dans l'image) puis ComfyUI sur `127.0.0.1:8188` (jamais exposé).
- `scripts/boot.sh` : point d'entrée. Journaux servis sur le port 8189 (dossier `/workspace/logs` seulement),
  préparation, puis boucle du worker ; en cas d'échec, la machine demande son arrêt au serveur.
- `.github/workflows/build-image.yml` : publie `ghcr.io/joshuaarts-project/infinitetalk-comfy:latest`.

Mettre à jour ComfyUI ou un nœud : changer son commit dans `scripts/setup-prod.sh` ; l'image se reconstruit seule.
