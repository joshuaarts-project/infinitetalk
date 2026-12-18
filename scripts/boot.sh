#!/usr/bin/env bash
# Point d'entrée de la machine GPU (CMD de l'image).
#  1. petit serveur HTTP sur le port 8189 qui sert UNIQUEMENT /workspace/logs (pour lire les journaux à distance) ;
#  2. setup-prod.sh (environnement, 7 modèles, ComfyUI sur 127.0.0.1:8188) ;
#  3. la boucle du worker (scripts/worker.py).
# Si ComfyUI ne démarre pas (ou s'il n'y a pas de worker), la machine demande son arrêt au serveur : une machine
# payée à la minute ne reste jamais allumée pour rien.
#
# Variables d'environnement (posées par le serveur à la création de la machine ; AUCUNE n'est écrite ici) :
#   MASSCONTENT_BASE_URL  adresse publique du serveur (ex. https://mass-content-app.vercel.app)
#   WORKER_SECRET         le seul secret de la machine (en-tête x-pipeline-secret), jamais affiché
#   HF_TOKEN       facultatif, lecture Hugging Face (repli des téléchargements)
#   RUNPOD_POD_ID (RunPod) ou NOVITA_WORKER_NAME (Novita) : identifie la machine auprès du serveur
# Aucune clé RunPod ni aucun identifiant AWS : s'ils sont présents, ils sont retirés avant le worker.
set -Euo pipefail

SCRIPTS=/opt/infinitetalk/scripts
LOGS=/workspace/logs
PORT_JOURNAUX=8189
MAX_PLANTAGES_WORKER=5

mkdir -p "$LOGS"
exec > >(tee -a "$LOGS/boot.log") 2>&1
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] boot: $*"; }

# Une valeur « REMPLACE_ICI_… » n'est pas remplie : on la traite comme absente.
for v in MASSCONTENT_BASE_URL WORKER_SECRET HF_TOKEN; do
  if [[ "${!v:-}" == REMPLACE_ICI_* ]]; then unset "$v"; fi
done

# 1. Journaux : SEUL le dossier /workspace/logs est servi (lecture seule, aucun autre fichier de la machine).
python3 -m http.server "$PORT_JOURNAUX" --bind 0.0.0.0 --directory "$LOGS" >/dev/null 2>&1 &
log "journaux servis sur le port $PORT_JOURNAUX (dossier logs/ seulement) ; machine ${RUNPOD_POD_ID:-inconnue}"

# Les dernières lignes utiles des journaux, envoyées avec la demande d'arrêt : le serveur les garde, et la cause
# d'un échec se lit sans accès à la machine. Tout ce qui ressemble à un secret est masqué avant l'envoi.
extrait_journaux() {
  { tail -n 12 "$LOGS/setup.log" 2>/dev/null; echo "--- comfyui.log"; tail -n 8 "$LOGS/comfyui.log" 2>/dev/null; } \
    | python3 -c '
import os, re, sys
t = sys.stdin.read()
for nom in ("WORKER_SECRET", "HF_TOKEN"):
    v = os.environ.get(nom)
    if v: t = t.replace(v, "***")
t = re.sub(r"hf_[A-Za-z0-9]{8,}", "hf_***", t)
t = re.sub(r"(?i)(x-amz-signature|signature|token|secret)=[^&\s]+", r"\1=***", t)
print(" | ".join(l.strip() for l in t.splitlines() if l.strip())[-1800:])'
}

# Demande l'arrêt de la machine au serveur ; réessaie chaque minute tant que le serveur n'a pas accepté.
# Le secret part par un fichier d'en-têtes (jamais dans la ligne de commande, jamais dans un journal).
demander_arret() {
  local raison="$1"
  log "demande d'arrêt de la machine : $raison"
  if [[ -z "${MASSCONTENT_BASE_URL:-}" || -z "${WORKER_SECRET:-}" ]]; then
    log "MASSCONTENT_BASE_URL ou WORKER_SECRET absent : impossible de prévenir le serveur ; la machine attend d'être arrêtée"
    sleep infinity
  fi
  local entetes corps code
  entetes="$(mktemp)"; chmod 600 "$entetes"
  printf 'x-pipeline-secret: %s\ncontent-type: application/json\n' "$WORKER_SECRET" > "$entetes"
  corps="$(python3 -c 'import json,os,socket,sys; print(json.dumps({"machineId": os.environ.get("RUNPOD_POD_ID") or os.environ.get("NOVITA_WORKER_NAME") or socket.gethostname(), "reason": sys.argv[1]}))' "$raison")"
  while true; do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -X POST -H @"$entetes" --data "$corps" "${MASSCONTENT_BASE_URL%/}/api/workers/runpod/terminate" || echo 000)"
    if [[ "$code" == 2* ]]; then log "arrêt accepté par le serveur (HTTP $code)"; break; fi
    log "arrêt pas encore accepté (HTTP $code) : nouvel essai dans 60 s"
    sleep 60
  done
  rm -f "$entetes"
  sleep infinity   # le serveur arrête la machine ; on ne redémarre rien en attendant
}

# Battement de PRÉPARATION : la machine se présente au serveur dès son démarrage, puis toutes les 2 min pendant
# le téléchargement des modèles (POST progress sans jobId). Le serveur repère ainsi en quelques minutes une machine
# qui n'a jamais démarré, et ne prend pas pour muette une machine qui télécharge. Le worker prend le relais ensuite.
battement_preparation() {
  [[ -n "${MASSCONTENT_BASE_URL:-}" && -n "${WORKER_SECRET:-}" ]] || return 0
  local entetes corps
  entetes="$(mktemp)"; chmod 600 "$entetes"
  printf 'x-pipeline-secret: %s\ncontent-type: application/json\n' "$WORKER_SECRET" > "$entetes"
  corps="$(python3 -c 'import json,os,socket; print(json.dumps({"machineId": os.environ.get("RUNPOD_POD_ID") or os.environ.get("NOVITA_WORKER_NAME") or socket.gethostname(), "etape": "preparation"}))')"
  while true; do
    curl -s -o /dev/null --max-time 20 -X POST -H @"$entetes" --data "$corps" "${MASSCONTENT_BASE_URL%/}/api/workers/runpod/progress" || true
    sleep 120
  done
}

# Triton (utilisé par SageAttention) compile un petit module C au premier usage du GPU : il lui faut un compilateur.
# L'image le contient depuis le 18/12/2026 ; filet pour une image plus ancienne (30 à 60 s au démarrage).
if ! command -v gcc >/dev/null 2>&1; then
  log "aucun compilateur C dans l'image : installation de gcc (Triton en a besoin)"
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends gcc libc6-dev) >>"$LOGS/boot.log" 2>&1 \
    || log "installation de gcc impossible : la préparation va sans doute échouer"
fi

# transformers doit rester en série 4 (le modèle de voix d'InfiniteTalk rend des états cachés vides en série 5).
# L'image la fixe depuis le 18/12/2026 ; filet pour une image plus ancienne (~30 s au démarrage).
if [[ -x /workspace/venv/bin/python ]] && /workspace/venv/bin/python -c "import transformers, sys; sys.exit(0 if transformers.__version__.startswith('5') else 1)" 2>/dev/null; then
  log "transformers en série 5 dans l'image : retour à 4.57.6"
  /workspace/venv/bin/python -m pip install -q "transformers==4.57.6" >>"$LOGS/boot.log" 2>&1 \
    || log "retour à transformers 4.57.6 impossible : la génération va sans doute échouer"
fi

# 2. Préparation (idempotente : un redémarrage ne refait que ce qui manque).
battement_preparation &
PID_BATTEMENT=$!
log "préparation (journal : logs/setup.log)"
if ! bash "$SCRIPTS/setup-prod.sh" >>"$LOGS/setup.log" 2>&1; then
  tail -n 20 "$LOGS/setup.log" || true
  kill "$PID_BATTEMENT" 2>/dev/null || true
  demander_arret "préparation échouée : $(extrait_journaux)"
fi
kill "$PID_BATTEMENT" 2>/dev/null || true
log "préparation terminée, ComfyUI prêt"

# 3. Boucle du worker.
WORKER="$SCRIPTS/worker.py"
if [[ ! -f "$WORKER" ]]; then
  demander_arret "aucun worker dans l'image ($WORKER)"
fi
# Le worker et la génération ne voient jamais de clé RunPod ni d'identifiant AWS.
unset RUNPOD_API_KEY AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
plantages=0
while true; do
  log "worker démarré (journal : logs/worker.log)"
  /workspace/venv/bin/python "$WORKER" >>"$LOGS/worker.log" 2>&1
  code=$?
  if (( code == 0 )); then
    log "le worker a demandé l'arrêt au serveur (inactif) : on attend l'arrêt"
    sleep infinity
  fi
  if (( code == 2 )); then
    demander_arret "configuration absente (MASSCONTENT_BASE_URL ou WORKER_SECRET)"
  fi
  plantages=$((plantages + 1))
  log "le worker s'est arrêté en erreur ($plantages/$MAX_PLANTAGES_WORKER, voir logs/worker.log)"
  if (( plantages >= MAX_PLANTAGES_WORKER )); then
    demander_arret "le worker a planté $MAX_PLANTAGES_WORKER fois de suite"
  fi
  sleep 15
done
