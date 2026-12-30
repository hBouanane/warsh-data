#!/bin/bash
# The run that made the phone model (clean-12000), as it was run on 25 December 2026:
#   cloud/train-final.sh 12000 ordinary-clean
# The code was unpacked in $W/code3. Everything it reads is listed in docs/DATA.md.
W=/opt/warsh; cd $W/code3; . $W/venv/bin/activate; export HF_HOME=$W/hf HOME=/root TQDM_DISABLE=1 ZIPFORMER_FAST_KERNELS=balancer,softmax,actlin,swoosh
export WANDB_API_KEY="$(curl -fsH 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/wandb-key)"
shutdown -c; shutdown -h +330
O=$W/student/$2
( K=$O/kept; mkdir -p $K; while sleep 5; do M=$O/last; [ -f $M/metrics.json ] || continue
  n=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['step'])" $M/metrics.json 2>/dev/null) || continue
  [ -d $K/$n ] && continue; sleep 3; rm -rf $K/part; mkdir $K/part && cp $M/{model.pt,config.json,vocab.json,metrics.json} $K/part/ && mv $K/part $K/$n; done ) &
COPY=$!
for try in 1 2 3; do python -u -W ignore train/train_student.py --heads small-full --data $W/student/data --teacher $W/student/teacher --sources $W/flac --spans $W/dataset/spans.jsonl --resume --workers 8 --wandb warsh-student --steps $1 --lr-epochs 0.15 --eval-every 500 --places $W/places --voices --also $W/hafs/now --also-times 3 --ordinary $W/student/folk6 --ordinary-times 5 --swaps $W/student/swaps-30k.jsonl --swap 0.3 --start $W/pretrained/model.pt --lr 0.0045 --out $O --run-name $2; CODE=$?; [ $CODE = 0 ] && break; sleep 20; done
sleep 20; kill $COPY; echo "train ended $CODE"; shutdown -c; shutdown -h +60
