# Training on Google Cloud

An L4 spot VM, resuming across preemptions. With $300 of credit this is
hundreds of hours rather than a handful.

| | on-demand | spot |
|---|---|---|
| `g2-standard-8` (1× L4, 8 vCPU, 32 GB) | ~$0.85/h | **~$0.27/h** |
| $300 buys | ~350 h | **~1,100 h** |

Spot instances can be taken back at thirty seconds' notice. That is only
workable because an interrupted run here costs minutes: the checkpoints live
on a persistent disk, the best is pushed to the Hub, and `--resume` restores
the optimiser moments and the schedule position rather than only the weights.

**L4 is compute capability 8.9, so it has native bfloat16.** The script picks
it automatically. This matters — on a T4 (sm_75) the same training discarded a
large share of batches to fp16 overflow, with no wider dtype to fall back to.

## 1. Quota

A new project has **zero GPU quota**, and this is the step that blocks people.
Check before anything else:

```bash
gcloud compute regions describe us-central1 \
  --format="value(quotas.filter(metric:NVIDIA_L4_GPUS).limit)"
```

If it is `0`, request an increase at *IAM & Admin → Quotas*, filtering for
`NVIDIA_L4_GPUS`. For spot you need **`PREEMPTIBLE_NVIDIA_L4_GPUS`**, which is
a separate quota from the on-demand one. Ask for 1. Approval is usually
minutes to a day.

## 2. Secrets

The startup script reads these from instance metadata, so they are never in
the repository:

- `hf-token` — a Hugging Face **write** token, for pulling the dataset and
  pushing checkpoints
- `wandb-key` — optional
- `dataset-repo`, `model-repo` — optional overrides
- `train-args` — optional, replaces the default training flags

## 3. Publish the dataset first

The VM fetches the splits rather than rebuilding them — 11 MB of parquet
against thirty minutes of work, which a spot VM may otherwise repeat several
times.

```bash
cd warsh-data && warsh-data build-dataset -o out/dataset --push Haitam03/warsh-phonemes
```

## 4. Create the disk and the VM

A separate persistent disk, so checkpoints outlive the instance:

```bash
gcloud compute disks create warsh-work --size=200GB --type=pd-balanced --zone=us-central1-a
```

```bash
gcloud compute instances create warsh-train \
  --zone=us-central1-a \
  --machine-type=g2-standard-8 \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --image-family=pytorch-latest-gpu --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --disk=name=warsh-work,device-name=work,mode=rw,auto-delete=no \
  --maintenance-policy=TERMINATE \
  --metadata-from-file=startup-script=cloud/startup.sh \
  --metadata=hf-token=YOUR_HF_TOKEN,wandb-key=YOUR_WANDB_KEY
```

`--instance-termination-action=STOP` rather than `DELETE`: a stopped instance
keeps its disks and configuration, so restarting it re-runs the startup script
and resumes.

The `pytorch-latest-gpu` image ships CUDA and PyTorch, which saves installing
a driver on every boot.

## 5. Watch it

```bash
gcloud compute ssh warsh-train --zone=us-central1-a --command="tail -f /var/log/warsh-train.log"
```

Or in Weights & Biases, which is less trouble and survives the VM.

## 6. After a preemption

```bash
gcloud compute instances start warsh-train --zone=us-central1-a
```

The startup script runs again, finds the dataset and checkpoints on the
persistent disk, and `--resume` continues from the last one. Nothing to
reconfigure.

To restart automatically, a small Cloud Scheduler job hitting
`compute.instances.start` every fifteen minutes is enough; a start on an
already-running instance is a no-op.

## Costs to keep an eye on

- The 200 GB persistent disk is about **$20/month** and bills whether or not
  the VM runs. Delete it when you are done.
- A stopped instance bills for its disks, not its GPU.
- Pulling audio from the Hub is ingress, which is free; pushing checkpoints is
  egress and small.

## If you would rather not stream the audio

Training fetches each clip's shard from the Hub on first use and caches a few.
On a GCE VM that is fast, but a full local copy avoids it entirely:

```bash
warsh-data pull Haitam03/warsh-v3 -o /mnt/disks/work/corpus
```

then add `--local /mnt/disks/work/corpus`. It is ~21 GB, so size the disk for
it.

**Untested.** I have no Google Cloud access from here, so these commands are
written from the documented flags rather than run. Expect to adjust the zone
for L4 availability, and check the quota step first — it is where this
usually stops.
