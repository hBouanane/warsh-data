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

# In a new region the way out to the internet may be made after the machine.
for _ in $(seq 60); do
  curl -fsS -m 5 -o /dev/null https://github.com 2>/dev/null && break
  sleep 5
done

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
# What to do once the machine is ready: "teacher" (the default) trains the
# large model, "student" the phone's, and "idle" nothing at all.
JOB="$(meta job)"
: "${JOB:=teacher}"
if [ "$JOB" = student ]; then
  # The machine is paid for by the minute and nothing here needs watching:
  # checkpoints are on the Hub and on the disk, which stopping keeps. So it
  # goes off when the job ends however it ends, setup included, after long
  # enough to log in and stop that (`sudo shutdown -c`).
  # After a failure it waits longer: a card given back may not be had again.
  trap 'CODE=$?; WAIT=$([ $CODE = 0 ] && echo 15 || echo 120)
        echo "=== student job ended ($CODE) $(date -Is); off in $WAIT min ==="
        shutdown -h +$WAIT' EXIT
  # And if it hangs instead of ending.
  MAX_HOURS="$(meta max-hours)"
  shutdown -h "+$(( ${MAX_HOURS:-24} * 60 ))"
fi
: "${DATASET_REPO:=Haitam03/warsh-phonemes-v3}"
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
export WORK
df -h "$WORK" | tail -1

# Everything the run needs, installed here rather than assumed of the image.
# A fresh VM, a different image family or a rebuilt one after a stockout in
# another zone should all end up in the same place.
export DEBIAN_FRONTEND=noninteractive
if ! command -v git >/dev/null || ! command -v ffmpeg >/dev/null; then
  apt-get update -qq
  # ffmpeg is not optional: the source recordings arrive as mp3 and are
  # converted here, and the augmentation shells out to it per clip.
  apt-get install -y -qq git ffmpeg curl ca-certificates
fi

# Python 3.12 through uv rather than apt. Debian has no 3.12 package and the
# deadsnakes archive is Ubuntu only, so apt would silently leave whatever the
# image shipped; uv fetches a build on any distro and takes seconds.
# HOME is not set for a metadata startup script, and `set -u` turns reading it
# into an immediate exit -- which is how the first boot died before installing
# anything at all.
export HOME="${HOME:-/root}"

# No progress bars. Google's metadata script runner reads this script's output
# with a line scanner, and a tqdm bar is one enormous line -- it writes a
# carriage return per update and never a newline. The 22 GB download overran
# that buffer and the runner killed the script outright, at 1,216 files of
# 1,494, with "bufio.Scanner: token too long" and exit status 120. Nothing
# about it looked like a crash from the log: the last line was a successful
# login, and the machine simply sat there.
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TQDM_DISABLE=1
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv python install 3.12

# A virtual environment, so the run does not depend on, or disturb, whatever
# the deep-learning image has in its own site-packages -- its torch is pinned
# to the image's CUDA and its transformers can be years behind.
if [ ! -x "$WORK/venv/bin/python" ]; then
  uv venv --python 3.12 "$WORK/venv"
fi
# shellcheck disable=SC1091
. "$WORK/venv/bin/activate"
python -V

if [ ! -d "$WORK/warsh-data" ]; then
  git clone -q "$REPO" "$WORK/warsh-data"
  git clone -q "$LAB" "$WORK/warsh-lab"
else
  git -C "$WORK/warsh-data" pull -q || true
fi

# torch from its own index: the wheels on PyPI are cpu-only on some platforms,
# and a cpu torch on an L4 fails as a slow run rather than as an error.
#
# cu128 to match the image. The deep-learning families were renamed and
# pytorch-latest-gpu, which this script named until today, no longer resolves;
# the current ones are common-cu129-ubuntu-2204-nvidia-580 and
# pytorch-2-9-cu129-ubuntu-2204, carrying a CUDA 12.9 driver. cu124 would run
# on it, a newer driver taking an older runtime, but this is the matched build.
if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  uv pip install -q torch --index-url https://download.pytorch.org/whl/cu128
fi
uv pip install -q -e "$WORK/warsh-lab"
uv pip install -q --no-deps -e "$WORK/warsh-data"
# hf_xet is not decoration: without it huggingface_hub falls back to plain
# HTTP, and the 22 GB of recordings took an hour and a half rather than twenty
# minutes -- most of the setup time on a fresh machine, paid again on every
# rebuild.
uv pip install -q "huggingface_hub[hf_xet]" pyarrow rapidfuzz quranic-phonemizer \
  soundfile "transformers>=4.38" bitsandbytes wandb av
python -c "import torch; print(f'torch {torch.__version__}, cuda {torch.cuda.is_available()}')"

export HF_HOME="$WORK/hf"
[ -n "$HF_TOKEN" ] && { hf auth login --token "$HF_TOKEN" --add-to-git-credential \
  || huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential; }
[ -n "$WANDB_KEY" ] && export WANDB_API_KEY="$WANDB_KEY"

cd "$WORK/warsh-data"

# Fetched rather than rebuilt: the splits are 11 MB of parquet against thirty
# minutes of manifest reading and phonemising, and a spot VM may do this
# several times.
# The index as well as the labels: build_cuts needs it to turn a clip's word
# range into a span query, and a machine that pulled the labels before it was
# published has everything except that one file.
if [ ! -f "$WORK/dataset/train.jsonl" ] || \
   [ ! -f "$WORK/dataset/phoneme_index.json" ]; then
  warsh-data pull-dataset "$DATASET_REPO" -o "$WORK/dataset"
fi

# The source recordings, and then the same audio as flac.
#
# A joined clip is cut out of its recording as one span, so the pause inside
# it is the one the reciter took rather than a silence invented at load time.
# That needs the recordings, which the corpus already publishes -- 22 GB of
# mp3, nothing to upload.
#
# They are converted because mp3 cannot be seeked into cheaply: twelve seconds
# out of one costs 190 ms and worsens with the position in the file, where
# flac costs 5 ms wherever it lands. Reading a join measures 10 ms against the
# 60-250 ms a GPU spends on a clip. Roughly 36 GB and fifteen minutes, once
# per machine, on a disk that outlives the run.
# Always, not "unless the directory exists". The first attempt was killed
# part-way and left 1,216 of 1,494 recordings, and the directory check then
# called it complete -- the run would have trained on 81% of the corpus
# without a word about the rest. snapshot_download skips what it already has,
# so a complete set costs a metadata check.
#
# The path comes in as an argument. Reading it from the environment needed
# WORK exported, which it was not, and this died on a KeyError after twenty
# minutes of install and label-pulling had gone right.
python - "$WORK/raw" <<'PULL'
import sys
from huggingface_hub import snapshot_download
snapshot_download("Haitam03/warsh-v3", repo_type="dataset",
                  allow_patterns="raw/*", max_workers=8,
                  local_dir=sys.argv[1])
PULL
echo "recordings on disk: $(find "$WORK/raw/raw" -name '*.mp3' | wc -l)"

# Counted, not "is the directory empty". A failed attempt leaves the per-
# reciter directories behind, which made the emptiness check call the job done
# and skip every file -- the run then reached training with no audio at all.
want_flac=$(find "$WORK/raw/raw" -name '*.mp3' 2>/dev/null | wc -l)
have_flac=$(find "$WORK/flac" -name '*.flac' 2>/dev/null | wc -l)
echo "recordings: $want_flac mp3, $have_flac already converted"
if [ "$have_flac" -lt "$want_flac" ]; then
  find "$WORK/raw/raw" -name '*.mp3' | while read -r src; do
    slug=$(basename "$(dirname "$src")")
    name=$(basename "$src" .mp3)
    out="$WORK/flac/$slug/$name.flac"
    [ -f "$out" ] && continue
    mkdir -p "$(dirname "$out")"
    # Written aside and renamed: an interrupted run otherwise leaves a half
    # file that the check above accepts, and the first sign of that is a
    # crash in the loader.
    #
    # -f flac goes with that, and is why the first attempt converted nothing:
    # ffmpeg takes the container from the file's extension, and ".part" is not
    # one it knows -- "Unable to find a suitable output format", once per
    # recording. Naming the format makes the output name irrelevant.
    #
    # -sample_fmt s16 is not optional either: an mp3 decodes to float and the
    # flac encoder follows it to 24 bits, eight of them decoder noise, which
    # does not compress, so the files came out larger than uncompressed audio.
    ffmpeg -loglevel error -nostdin -y -i "$src" \
      -ar 16000 -ac 1 -sample_fmt s16 -c:a flac -compression_level 8 \
      -f flac "$out.part" && mv "$out.part" "$out"
  done
  echo "converted $(find "$WORK/flac" -name '*.flac' | wc -l) recordings"
fi

if [ "$JOB" = idle ]; then
  echo "=== ready, and told to do nothing $(date -Is) ==="
  exit 0
fi

if [ "$JOB" = student ]; then
  STUDENT="$WORK/student"
  STUDENT_REPO="$(meta student-repo)"
  python train/prepare_student.py --data "$WORK/dataset" --out "$STUDENT/data"
  # Once per machine. It carries on from where it was if it is interrupted.
  python -u train/teach.py --data "$STUDENT/data" --out "$STUDENT/teacher" \
    --teacher Haitam03/warsh-ctc-v2 --revision 98bcfa3c96 --subfolder last \
    --sources "$WORK/flac" --spans "$WORK/dataset/spans.jsonl" \
    $(meta teach-args)
  # Zipformer's fused kernels, if they give here what its own code gives.
  if (cd train/zipformer_icefall && python -W ignore check_fast_kernels.py) \
       > "$STUDENT/kernels.log" 2>&1; then
    # Not channels_last, the fifth: it moves the input's convolution to cuDNN,
    # which takes 3.1 s to prepare for each length of batch it has not met,
    # against 23 ms to do the work without it. Here most lengths are new.
    export ZIPFORMER_FAST_KERNELS=balancer,softmax,actlin,swoosh
    echo "fast kernels: checked, on"
  else
    echo "fast kernels: off; $(tail -1 "$STUDENT/kernels.log")"
  fi
  PUSH="${STUDENT_REPO:-Haitam03/warsh-student-zipformer-v1}"
  student() {
    # shellcheck disable=SC2068
    python -u -W ignore train/train_student.py --data "$STUDENT/data" \
      --teacher "$STUDENT/teacher" --sources "$WORK/flac" \
      --spans "$WORK/dataset/spans.jsonl" --resume --workers 8 \
      --push "$PUSH" --wandb warsh-student $@
  }
  # Hafs's recitation of words Warsh says another way, for --also. Kept out
  # of $WORK/flac, where the recordings are counted, and linked into it.
  if [ "$(meta hafs)" = yes ]; then
    # Another choice of ayat makes another folder; "now" is the present one.
    MADE="$WORK/hafs/clips-$(md5sum train/hafs_ayat.json | cut -c1-8)"
    python -u -W ignore train/hafs.py make --picked train/hafs_ayat.json \
      --vocab "$STUDENT/data/vocab.json" --flac "$WORK/hafs/flac" \
      --out "$MADE" \
      --teacher Haitam03/warsh-ctc-v2 --revision 98bcfa3c96 --subfolder last
    ln -sfn "$MADE" "$WORK/hafs/now"
    for d in "$WORK"/hafs/flac/*; do ln -sfn "$d" "$WORK/flac/$(basename "$d")"; done
  fi
  # Which letters can be exchanged for which, for --swaps. No audio is made.
  SWAPS="$(meta swaps-args)"
  if [ -n "$SWAPS" ]; then
    # shellcheck disable=SC2086
    python -u -W ignore train/swaps.py --data "$STUDENT/data" \
      --teacher "$STUDENT/teacher" --sources "$WORK/flac" \
      --spans "$WORK/dataset/spans.jsonl" --workers 8 $SWAPS
  fi
  # shellcheck disable=SC2046
  student --out "$STUDENT/run" $(meta student-args)

  # And then, if that was a trial and went well, the whole of it. Read now
  # and not at the start, so that it can still be changed during the trial.
  THEN="$(meta then-args)"
  if [ -n "$THEN" ]; then
    # shellcheck disable=SC2046
    if python train/good_enough.py $(meta trial-metrics) $(meta good-enough); then
      python -u train/teach.py --data "$STUDENT/data" --out "$STUDENT/teacher" \
        --teacher Haitam03/warsh-ctc-v2 --revision 98bcfa3c96 --subfolder last \
        --sources "$WORK/flac" --spans "$WORK/dataset/spans.jsonl"
      # Real rooms and noises, for --places. Checked against the sum we were
      # given, since they come from a place that is not ours.
      SUM="$(meta places-sha256)"
      if [ -n "$SUM" ] && [ ! -d "$WORK/places" ]; then
        curl -fsSL --retry 5 -o "$WORK/rirs.zip" \
          https://www.openslr.org/resources/28/rirs_noises.zip
        echo "$SUM  $WORK/rirs.zip" | sha256sum -c -
        rm -rf "$WORK/places.part"
        python -c 'import sys, zipfile
zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \
          "$WORK/rirs.zip" "$WORK/places.part"
        mv "$WORK/places.part" "$WORK/places"
        rm "$WORK/rirs.zip"
      fi
      student --out "$STUDENT/full" $(meta then-args)
    fi
  fi
  exit 0
fi

# Clips that stop mid-phrase, built once. Choosing where to cut each one
# needs a forward pass of the encoder, so this is GPU work and it is the
# reason it belongs here rather than on a laptop: a 4 GB card does about one
# clip a second, which is eight hours for twenty thousand. This machine also
# has every recording, where a laptop may hold a subset and would silently
# give cuts from some reciters and not others.
if [ ! -f "$WORK/dataset/cuts.jsonl" ]; then
  WARSH_FLAC="$WORK/flac" WARSH_DATA="$WORK/dataset" \
    python train/build_cuts.py "${CUTS:-20000}" cuda 8 \
    || echo "cut building failed; training will run without them"
fi

# --resume is unconditional. On the first boot there is nothing to resume from
# and it starts fresh; on every boot after a preemption it continues.
python train/train_ctc.py \
  --data "$WORK/dataset" \
  --sources "$WORK/flac" \
  --spans "$WORK/dataset/spans.jsonl" \
  --gaps "$WORK/dataset/gaps.json" \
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
