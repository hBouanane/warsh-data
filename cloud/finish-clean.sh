#!/bin/bash
# The full check of the clean set, on the machine that holds every recording:
#   sudo bash cloud/finish-clean.sh       (about an hour on an L4)
# Expects this repository's train/ and src/ and the small input files in $C.
set -e
W=/opt/warsh; C=$W/clean; cd $C
. $W/venv/bin/activate
export HF_HOME=$W/hf HOME=/root TQDM_DISABLE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p heard

# 1. What the teacher heard before, without its guesses, which are large.
python - <<'P'
import numpy as np
from pathlib import Path
names, over = [], []
for p in sorted(Path("/opt/warsh/student/teacher").glob("part-*.npz")):
    with np.load(p, allow_pickle=False) as z:
        names += z["names"].tolist(); over += z["over"].tolist()
np.savez_compressed("heard/train-val.npz", names=np.array(names), over=np.array(over, np.int16))
print("heard before:", len(names), "of them 4 or more apart:", sum(o >= 4 for o in over), flush=True)
P

# 2. The test clips, which it never heard.
python -u -W ignore train/teach.py --data $W/student/data --splits test \
  --teacher $W/teacher/step6000 --sources $W/flac \
  --spans $W/dataset/spans.jsonl --out $C/teacher-test --workers 6
python - <<'P'
import numpy as np
from pathlib import Path
parts = [np.load(p, allow_pickle=False) for p in sorted(Path("teacher-test").glob("part-*.npz"))]
np.savez_compressed("heard/test.npz", names=np.concatenate([z["names"] for z in parts]), over=np.concatenate([z["over"] for z in parts]))
P

# 3. Places to cut, for the two splits that had none.
for S in val:700 test:1500; do
  D=cuts-${S%:*}; mkdir -p $D
  cp $W/dataset/${S%:*}.jsonl $D/train.jsonl
  ln -sf $W/dataset/spans.jsonl $W/dataset/phoneme_index.json $D/
  WARSH_DATA=$C/$D WARSH_FLAC=$W/flac python -u -W ignore train/build_cuts.py ${S#*:} cuda 8 | tail -4
done

# 4. The set itself.
python -u train/build_clean.py --data $W/dataset --spans $W/dataset/spans.jsonl \
  --texts singles.jsonl --heard heard --flac $W/flac \
  --cuts cuts.jsonl cuts-val/cuts.jsonl cuts-test/cuts.jsonl --out out
tar czf out.tgz out heard cuts-val/cuts.jsonl cuts-test/cuts.jsonl
echo "finished $(date -Is)"
