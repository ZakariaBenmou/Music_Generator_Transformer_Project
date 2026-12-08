#!/usr/bin/env bash
# Pré-entraînement (étape 7) : 1 G tokens depuis le modèle de l'essai.
# - graine 1 : un autre ordre des données que l'essai (graine 0), qui a vu ses premiers 100 M tokens ;
# - échauffement 5 % (≈ 95 pas) : repartir avec un optimiseur neuf provoque sinon un pic de perte ;
# - réglages accélérés par défaut de train.py (bf16 + arrondi stochastique, fla, compile).
# Relançable après une coupure : reprend au dernier checkpoint (--resume), un toutes les ~30 min.
#
# Lancement : comme service systemd utilisateur, HORS du groupe de processus de
# l'application Claude (sinon fermer l'application, ou un manque de mémoire dans
# un autre processus lancé par elle, tue aussi l'entraînement — c'est arrivé le 28/11) :
#   systemd-run --user --unit=pretrain-1b --collect -p WorkingDirectory=$PWD \
#       bash -c 'scripts/run_pretrain.sh >> runs/pretrain_1b.log 2>&1'
# État : systemctl --user status pretrain-1b ; arrêt : systemctl --user stop pretrain-1b
set -euo pipefail
cd "$(dirname "$0")/.."

if pgrep -f "scripts/train.py .*--out runs/pretrain_1b" > /dev/null; then
    echo "[$(date '+%F %T')] déjà en cours, rien à faire"
    exit 0
fi
if [ -f runs/pretrain_1b/final/config.json ]; then
    echo "[$(date '+%F %T')] déjà terminé : runs/pretrain_1b/final"
    exit 0
fi

echo "[$(date '+%F %T')] pré-entraînement 1 G tokens (reprise si un checkpoint existe)"
./venv/bin/python scripts/train.py --phase full --init runs/essai_full/final \
    --out runs/pretrain_1b --total-tokens 1e9 --seed 1 \
    --eval-every 50 --save-every 20 --resume
echo "[$(date '+%F %T')] pré-entraînement terminé"
