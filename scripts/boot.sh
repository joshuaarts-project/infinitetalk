#!/usr/bin/env bash
# Point d'entrée de la machine GPU (CMD de l'image).
#  1. petit serveur HTTP sur le port 8189 qui sert UNIQUEMENT /workspace/logs (pour lire les journaux à distance) ;
#  2. setup-prod.sh (environnement, 7 modèles, ComfyUI sur 127.0.0.1:8188) ;
#  3. la boucle du worker (scripts/worker.py, fourni à l'étape suivante).
# Si ComfyUI ne démarre pas (ou s'il n'y a pas de worker), la machine demande son arrêt au serveur : une machine
# payée à la minute ne reste jamais allumée pour rien.
#
# Variables d'environnement (posées par le serveur à la création de la machine ; AUCUNE n'est écrite ici) :
#   SERVER_URL     adresse du site (ex. https://mass-content-app.vercel.app)
#   WORKER_SECRET  le seul secret de la machine (en-tête x-worker-secret), jamais affiché
#   HF_TOKEN       facultatif, lecture Hugging Face (repli des téléchargements)
#   RUNPOD_POD_ID  posé par RunPod : identifie la machine auprès du serveur
set -Euo pipefail

SCRIPTS=/opt/infinitetalk/scripts
LOGS=/workspace/logs
PORT_JOURNAUX=8189
MAX_PLANTAGES_WORKER=5

mkdir -p "$LOGS"
exec > >(tee -a "$LOGS/boot.log") 2>&1
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] boot: $*"; }

# Une valeur « REMPLACE_ICI_… » n'est pas remplie : on la traite comme absente.
for v in SERVER_URL WORKER_SECRET HF_TOKEN; do
  if [[ "${!v:-}" == REMPLACE_ICI_* ]]; then unset "$v"; fi
done

# 1. Journaux : SEUL le dossier /workspace/logs est servi (lecture seule, aucun autre fichier de la machine).
python3 -m http.server "$PORT_JOURNAUX" --bind 0.0.0.0 --directory "$LOGS" >/dev/null 2>&1 &
log "journaux servis sur le port $PORT_JOURNAUX (dossier logs/ seulement) ; machine ${RUNPOD_POD_ID:-inconnue}"

# Demande l'arrêt de la machine au serveur ; réessaie chaque minute tant que le serveur n'a pas accepté.
# Le secret part par un fichier d'en-têtes (jamais dans la ligne de commande, jamais dans un journal).
demander_arret() {
  local raison="$1"
  log "demande d'arrêt de la machine : $raison"
  if [[ -z "${SERVER_URL:-}" || -z "${WORKER_SECRET:-}" ]]; then
    log "SERVER_URL ou WORKER_SECRET absent : impossible de prévenir le serveur ; la machine attend d'être arrêtée"
    sleep infinity
  fi
  local entetes corps code
  entetes="$(mktemp)"; chmod 600 "$entetes"
  printf 'x-worker-secret: %s\ncontent-type: application/json\n' "$WORKER_SECRET" > "$entetes"
  corps="$(python3 -c 'import json,os,sys; print(json.dumps({"podId": os.environ.get("RUNPOD_POD_ID", ""), "raison": sys.argv[1]}))' "$raison")"
  while true; do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -X POST -H @"$entetes" --data "$corps" "${SERVER_URL%/}/api/gpu/arret" || echo 000)"
    if [[ "$code" == 2* ]]; then log "arrêt accepté par le serveur (HTTP $code)"; break; fi
    log "arrêt pas encore accepté (HTTP $code) : nouvel essai dans 60 s"
    sleep 60
  done
  rm -f "$entetes"
  sleep infinity   # le serveur arrête la machine ; on ne redémarre rien en attendant
}

# 2. Préparation (idempotente : un redémarrage ne refait que ce qui manque).
log "préparation (journal : logs/setup.log)"
if ! bash "$SCRIPTS/setup-prod.sh" >>"$LOGS/setup.log" 2>&1; then
  tail -n 20 "$LOGS/setup.log" || true
  demander_arret "préparation échouée : ComfyUI n'a pas démarré (voir logs/setup.log et logs/comfyui.log)"
fi
log "préparation terminée, ComfyUI prêt"

# 3. Boucle du worker.
WORKER="$SCRIPTS/worker.py"
if [[ ! -f "$WORKER" ]]; then
  demander_arret "aucun worker dans l'image ($WORKER)"
fi
plantages=0
while true; do
  log "worker démarré"
  if /workspace/venv/bin/python "$WORKER" >>"$LOGS/worker.log" 2>&1; then
    demander_arret "le worker s'est terminé normalement"
  fi
  plantages=$((plantages + 1))
  log "le worker s'est arrêté en erreur ($plantages/$MAX_PLANTAGES_WORKER, voir logs/worker.log)"
  if (( plantages >= MAX_PLANTAGES_WORKER )); then
    demander_arret "le worker a planté $MAX_PLANTAGES_WORKER fois de suite"
  fi
  sleep 15
done
