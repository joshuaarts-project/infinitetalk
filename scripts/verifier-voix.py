"""Contrôle au BUILD de l'image : le modèle de voix d'InfiniteTalk (nœud MultiTalkWav2VecEmbeds de
ComfyUI-WanVideoWrapper) rend bien ses « états cachés ». Avec transformers 5, il les rendait vides (None) et TOUTE
génération échouait (« 'NoneType' object is not subscriptable », premier essai réel du 18/12/2026).
Poids au hasard, sur processeur, une seconde de son : on vérifie la forme, pas la qualité."""
import importlib.util
import json
import os
import sys

import torch
import transformers

DOSSIER = sys.argv[1] if len(sys.argv) > 1 else "/workspace/ComfyUI/custom_nodes/ComfyUI-WanVideoWrapper/multitalk"

spec = importlib.util.spec_from_file_location("wav2vec2_multitalk", os.path.join(DOSSIER, "wav2vec2.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

config = transformers.Wav2Vec2Config(**json.load(open(os.path.join(DOSSIER, "wav2vec2_config.json"))))
modele = module.Wav2Vec2Model(config).eval()
with torch.no_grad():
    sortie = modele(torch.randn(1, 16000), seq_len=25, output_hidden_states=True)
etats = getattr(sortie, "hidden_states", None)
if not etats or len(etats) < 2:
    sys.exit(f"ÉCHEC : le modèle de voix ne rend pas ses états cachés (transformers {transformers.__version__})")
print(f"modèle de voix OK : {len(etats)} états cachés, forme {tuple(etats[-1].shape)} (transformers {transformers.__version__})")
