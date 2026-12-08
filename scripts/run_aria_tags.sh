#!/usr/bin/env bash
# Affinage d'aria-medium-base avec les tags (remplace le modèle Qwen pour la génération : meilleure musique).
# - départ : models/aria-medium-tags-init (scripts/add_tag_tokens_aria.py : 92 tokens de tags, sans key/mode) ;
# - en-têtes : tags principaux gardés 6 fois sur 10, avancés (polyphony, register, complexity) 5 fois sur 10 ;
# - mélange 75 % Aria / 25 % MuseScore, pas de texte ; contexte 8 192 ;
# - 150 M tokens, 256 k tokens par pas (≈ 573 pas, ≈ 6,6 h à 6 300 tok/s), LR 3e-5, embeddings et tête 1e-4 ;
# - meilleur modèle MuseScore dans best/, on évalue final/.
# Relançable après une coupure (--resume). runs/aria_tags2 : relance du 03/12 sans les 4 fichiers MuseScore
# à silences géants (--max-time-run 20) ; runs/aria_tags (arrêté au pas 389) les contenait.
#   systemd-run --user --unit=train-aria --collect -p WorkingDirectory=$PWD \
#       bash -c 'scripts/run_aria_tags.sh >> runs/aria_tags2.log 2>&1'
set -euo pipefail
cd "$(dirname "$0")/.."

if pgrep -f "scripts/train_aria[.]py .*--out runs/aria_tags2" > /dev/null; then
    echo "[$(date '+%F %T')] déjà en cours, rien à faire"
    exit 0
fi
if [ -f runs/aria_tags2/final/config.json ]; then
    echo "[$(date '+%F %T')] déjà terminé : runs/aria_tags2/final"
    exit 0
fi

echo "[$(date '+%F %T')] affinage Aria + tags (reprise si un checkpoint existe)"
./venv/bin/python scripts/train_aria.py --init models/aria-medium-tags-init --out runs/aria_tags2 \
    --total-tokens 150e6 --tokens-per-step 262144 --seq-len 8192 --micro-batch 4 \
    --lr 3e-5 --emb-lr 1e-4 --mix aria=0.75,musescore=0.25 \
    --tags data/tags/tags.tsv --tag-keep 0.6,0.5 \
    --eval-every 25 --eval-seqs 32 --save-every 20 --save-best musescore \
    --seed 5 --resume
echo "[$(date '+%F %T')] affinage Aria + tags terminé"
