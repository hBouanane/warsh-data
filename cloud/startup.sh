#!/usr/bin/env bash
# Startup script for a GCE spot VM. Runs on every boot, including the boot
# that follows a preemption -- which is the point.
#
# A spot L4 is roughly a third the price of on-demand and can be taken away at
# any moment with thirty seconds' notice. That is only usable if an
# interrupted run costs minutes rather than the whole job, so everything here
# is built around resuming:
#
#   * the dataset comes from the Hub, not from this disk, so a fresh VM has it
#     in a minute rather than rebuilding it in thirty
#   * training writes checkpoints to a persistent disk that survives the VM
#   * --resume restores the optimiser moments and the schedule position, not
#     just the weights
#   * --push keeps the best checkpoint on the Hub, so even losing the disk
#     costs only the steps since the last improvement
#
# Secrets come from instance metadata rather than this file; see README.md.

set -euo pipefail
exec > >(tee -a /var/log/warsh-train.log) 2>&1
echo "=== boot $(date -Is) ==="

WORK=/mnt/disks/work
REPO=https://github.com/hBouanane/warsh-data.git
LAB=https://github.com/hBouanane/warsh-lab.git

meta() {
  curl -fsH "Metadata-Flavor: Google" \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" \
    2>/dev/null || true
}

HF_TOKEN="$(meta hf-token)"
WANDB_KEY="$(meta wandb-key)"
DATASET_REPO="$(meta dataset-repo)"
MODEL_REPO="$(meta model-repo)"
TRAIN_ARGS="$(meta train-args)"
: "${DATASET_REPO:=Haitam03/warsh-phonemes}"
: "${MODEL_REPO:=Haitam03/warsh-ctc-v1}"

# A separate data disk is optional. It earns its keep on a preemptible
# instance, where the VM can be destroyed; on an on-demand one, STOP keeps the
# boot disk and the Hub holds the best checkpoint anyway, so attaching a
# second disk is cost without benefit. Use it if it is there, fall back to the
# boot disk if it is not.
if [ -e /dev/disk/by-id/google-work ]; then
  # Formatted once, on the first boot only: reformatting on a later boot
  # would throw away every checkpoint on it.
  if ! blkid /dev/disk/by-id/google-work >/dev/null 2>&1; then
    mkfs.ext4 -F -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard \
      /dev/disk/by-id/google-work
  fi
  mkdir -p "$WORK"
  mount -o discard,defaults /dev/disk/by-id/google-work "$WORK" || true
else
  WORK=/opt/warsh
  echo "no data disk attached; working on the boot disk at $WORK"
  mkdir -p "$WORK"
fi
chmod 777 "$WORK"
df -h "$WORK" | tail -1

if [ ! -d "$WORK/warsh-data" ]; then
  git clone -q "$REPO" "$WORK/warsh-data"
  git clone -q "$LAB" "$WORK/warsh-lab"
else
  git -C "$WORK/warsh-data" pull -q || true
fi

pip install -q -e "$WORK/warsh-lab"
pip install -q --no-deps -e "$WORK/warsh-data"
pip install -q huggingface_hub pyarrow rapidfuzz quranic-phonemizer \
  soundfile "transformers>=4.38" bitsandbytes wandb

export HF_HOME="$WORK/hf"
[ -n "$HF_TOKEN" ] && huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential
[ -n "$WANDB_KEY" ] && export WANDB_API_KEY="$WANDB_KEY"

cd "$WORK/warsh-data"

# Fetched rather than rebuilt: the splits are 11 MB of parquet against thirty
# minutes of manifest reading and phonemising, and a spot VM may do this
# several times.
if [ ! -f "$WORK/dataset/train.jsonl" ]; then
  warsh-data pull-dataset "$DATASET_REPO" -o "$WORK/dataset"
fi

# --resume is unconditional. On the first boot there is nothing to resume from
# and it starts fresh; on every boot after a preemption it continues.
python train/train_ctc.py \
  --data "$WORK/dataset" \
  --out "$WORK/model" \
  --push "$MODEL_REPO" \
  --resume \
  --wandb warsh-ctc \
  --run-name "l4-spot" \
  ${TRAIN_ARGS:---batch-size 8 --accum 4 --epochs 5 --adam8bit}

echo "=== training returned $? at $(date -Is) ==="
# Deliberately not shutting the VM down here. A run that finished should be
# inspected, and a run that crashed should be readable in this log rather than
# vanishing with the instance.
