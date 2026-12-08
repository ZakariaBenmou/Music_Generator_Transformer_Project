#!/usr/bin/env bash
# Entraînement aux tags (étape texte → partition, version « tags ») depuis le modèle affiné MuseScore.
# - modèle de départ : models/finetune-ms-tags-init (runs/finetune_ms/best + 50 tokens de tags,
#   scripts/add_tag_tokens.py) ; tags : data/tags/tags.tsv (scripts/build_tags.py) ;
# - en-têtes : tags principaux gardés 6 fois sur 10, avancés 3 fois sur 10, compositeur retiré ;
# - mélange 75 % Aria (porte la plupart des tags), 20 % MuseScore (garde le style partition), 5 % texte ;
# - 200 M tokens, 256 k tokens par pas (≈ 760 pas, ≈ 10 h), LR 3e-5, embeddings 2e-4
#   (les nouveaux tokens partent de zéro) ; meilleur modèle MuseScore dans best/, sans arrêt anticipé : on évalue final/
# Relançable après une coupure (--resume).
#   systemd-run --user --unit=train-tags --collect -p WorkingDirectory=$PWD \
#       bash -c 'scripts/run_tags.sh >> runs/tags.log 2>&1'
set -euo pipefail
cd "$(dirname "$0")/.."

if pgrep -f "scripts/train[.]py .*--out runs/tags" > /dev/null; then
    echo "[$(date '+%F %T')] déjà en cours, rien à faire"
    exit 0
fi
if [ -f runs/tags/final/config.json ]; then
    echo "[$(date '+%F %T')] déjà terminé : runs/tags/final (meilleur : runs/tags/best)"
    exit 0
fi

echo "[$(date '+%F %T')] entraînement aux tags (reprise si un checkpoint existe)"
./venv/bin/python scripts/train.py --phase full --init models/finetune-ms-tags-init \
    --out runs/tags --total-tokens 200e6 --tokens-per-step 262144 \
    --lr 3e-5 --emb-lr 2e-4 --mix aria=0.75,musescore=0.20,text=0.05 \
    --tags data/tags/tags.tsv --tag-keep 0.6,0.3 \
    --eval-every 25 --eval-seqs 64 --save-every 20 \
    --save-best musescore --sample-source musescore \
    --seed 3 --resume
echo "[$(date '+%F %T')] entraînement aux tags terminé"
