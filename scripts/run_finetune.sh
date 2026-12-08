#!/usr/bin/env bash
# Affinage sur MuseScore (étape 3 du plan) depuis le modèle pré-entraîné 1 G tokens.
# - mélange en tokens : 75 % MuseScore (≈ 3 époques de 32 M), 20 % Aria, 5 % texte ;
# - LR 2e-5 (4e-5 pour les embeddings), échauffement 5 %, cosinus ;
# - 256 k tokens par pas (≈ 500 pas) : peu de données, des mises à jour plus fréquentes ;
# - éval tous les 25 pas sur 64 séquences ; le meilleur modèle sur la validation
#   MuseScore est exporté dans best/, arrêt après 4 évals sans progrès.
# Relançable après une coupure : reprend au dernier checkpoint (--resume).
#
# Lancement (hors du groupe de processus de l'application Claude) :
#   systemd-run --user --unit=finetune-ms --collect -p WorkingDirectory=$PWD \
#       bash -c 'scripts/run_finetune.sh >> runs/finetune_ms.log 2>&1'
# État : systemctl --user status finetune-ms ; arrêt : systemctl --user stop finetune-ms
set -euo pipefail
cd "$(dirname "$0")/.."

if pgrep -f "scripts/train[.]py .*--out runs/finetune_ms" > /dev/null; then
    echo "[$(date '+%F %T')] déjà en cours, rien à faire"
    exit 0
fi
if [ -f runs/finetune_ms/final/config.json ]; then
    echo "[$(date '+%F %T')] déjà terminé : runs/finetune_ms/final (meilleur : runs/finetune_ms/best)"
    exit 0
fi

echo "[$(date '+%F %T')] affinage MuseScore (reprise si un checkpoint existe)"
./venv/bin/python scripts/train.py --phase full --init runs/pretrain_1b/final \
    --out runs/finetune_ms --total-tokens 130e6 --tokens-per-step 262144 \
    --lr 2e-5 --mix musescore=0.75,aria=0.20,text=0.05 \
    --eval-every 25 --eval-seqs 64 --save-every 20 \
    --save-best musescore --patience 4 --sample-source musescore \
    --seed 2 --resume
echo "[$(date '+%F %T')] affinage terminé"
