#!/usr/bin/env bash
# Comparaison avant / après affinage (à lancer quand runs/finetune_ms/best existe et que le GPU est libre).
# Mêmes débuts de morceaux et même graine pour les deux modèles ; ~1 h 30 au total.
#   systemd-run --user --unit=compare-ft --collect -p WorkingDirectory=$PWD \
#       bash -c 'scripts/run_compare_finetune.sh >> outputs/compare_finetune.log 2>&1'
set -euo pipefail
cd "$(dirname "$0")/.."
PRE=runs/pretrain_1b/final
FT=runs/finetune_ms/best
PY=./venv/bin/python

[ -f outputs/compare_baseline_ft.json ] || \
    $PY scripts/compare_baseline.py --ours $FT --out outputs/compare_baseline_ft.json
for m in pretrain finetune; do
    M=$PRE; [ $m = finetune ] && M=$FT
    [ -f outputs/gen_cmp/${m}_continue/report.json ] || \
        $PY scripts/generate.py --model $M --out outputs/gen_cmp/${m}_continue --mode continue --n 8 --seed 0
    [ -f outputs/gen_cmp/${m}_scratch/report.json ] || \
        $PY scripts/generate.py --model $M --out outputs/gen_cmp/${m}_scratch --mode scratch --n 8 --seed 0
done
$PY scripts/compare_finetune.py
echo "[$(date '+%F %T')] comparaison terminée"
