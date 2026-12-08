#!/usr/bin/env bash
# Essai court (étape 6) : attend la fin de la tokenisation d'Aria, puis
# phase emb (20 M tokens) puis phase full (80 M tokens).
# Relançable : une phase terminée (final/ présent) est sautée, une phase
# interrompue reprend depuis son dernier checkpoint (--resume).
#
# Lancement détaché :
#   setsid nohup scripts/run_trial.sh > runs/essai.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./venv/bin/python
STATS=data/tokens/aria/train/stats.json

echo "[$(date '+%F %T')] attente de la fin de la tokenisation d'Aria ($STATS)"
until [ -f "$STATS" ] && ! pgrep -f "tokenize_dataset.py --source aria" > /dev/null; do
    sleep 60
done
echo "[$(date '+%F %T')] tokenisation terminée : $(tr -d '\n' < "$STATS")"

if [ ! -f runs/essai_emb/final/config.json ]; then
    echo "[$(date '+%F %T')] phase emb"
    $PY scripts/train.py --phase emb --out runs/essai_emb --total-tokens 20e6 \
        --eval-every 10 --save-every 10 --resume
fi

if [ ! -f runs/essai_full/final/config.json ]; then
    echo "[$(date '+%F %T')] phase full"
    $PY scripts/train.py --phase full --init runs/essai_emb/final --out runs/essai_full \
        --total-tokens 80e6 --eval-every 20 --save-every 10 --resume
fi
echo "[$(date '+%F %T')] essai terminé"
