#!/bin/bash
# The run that labelled the ordinary voices, as it was run on 25 December 2026.
# label.sh GROUPS : ordinary recordings, labelled by the 6,000 checkpoint, in four shares at once
W=/opt/warsh; cd $W/code3; . $W/venv/bin/activate; export HF_HOME=$W/hf HOME=/root TQDM_DISABLE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_TOKEN="$(curl -fsH 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/hf-token)"
S=$W/student/folk6-shares; mkdir -p $S; shutdown -c; shutdown -h +420
share(){ for try in 1 2 3; do python -u -W ignore train/ordinary.py --groups $2 --share $1/4 --teacher $W/teacher/step6000 --vocab $W/student/data/vocab.json --flac $W/flac --quran $W/code3/hafs.json --out $S/$1 && return 0; sleep 30; done; return 1; }
PIDS=; for i in 0 1 2 3; do share $i $1 & PIDS="$PIDS $!"; sleep 8; done
CODE=0; for p in $PIDS; do wait $p || CODE=1; done
[ $CODE = 0 ] && { python -c "import sys; sys.path[:0]=['train','src']; from pathlib import Path; from ordinary import gather; print(gather(Path('$S'),Path('$W/student/folk6')),'clips together')" || CODE=1; }
echo "label ended $CODE"; shutdown -c; shutdown -h +60; exit $CODE
