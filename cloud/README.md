# Training on Google Cloud

An L4 spot VM, resuming across preemptions. With $300 of credit this is
hundreds of hours rather than a handful.

| | on-demand | spot |
|---|---|---|
| `g2-standard-8` (1× L4, 8 vCPU, 32 GB) | ~$0.85/h | ~$0.27/h |
| $300 buys | ~350 h | ~1,100 h |

On-demand and spot are **separate quotas** (`NVIDIA_L4_GPUS` against
`PREEMPTIBLE_NVIDIA_L4_GPUS`); being granted one does not give you the other.
On-demand is simpler and 350 hours is already several epochs, so it is the
better starting point if that is the quota you have.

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

## 4. Create the VM

On-demand, with no second disk:

```bash
gcloud compute instances create warsh-train \
  --zone=europe-west4-a \
  --machine-type=g2-standard-8 \
  --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
  --boot-disk-size=150GB --boot-disk-type=pd-balanced \
  --maintenance-policy=TERMINATE \
  --metadata-from-file=startup-script=cloud/startup.sh \
  --metadata=hf-token=YOUR_HF_TOKEN,wandb-key=YOUR_WANDB_KEY
```

150 GB covers the image (~50 GB), three checkpoints with their optimiser
state (~21 GB for a 580M model) and the splits, with room to spare. Add
another 25 GB if you intend to pull the audio corpus locally.

**Stop it when you are not training.** On-demand bills by the second while the
instance runs, about $20 a day idle:

```bash
gcloud compute instances stop warsh-train --zone=europe-west4-a
```

A stopped instance keeps its boot disk and its configuration, so starting it
again re-runs the startup script and `--resume` continues. Only the disk
bills while it is stopped, a few dollars a month.

### Only on a preemptible instance

A spot VM can be destroyed rather than stopped, so there a separate disk is
worth it:

```bash
gcloud compute disks create warsh-work --size=200GB --type=pd-balanced --zone=europe-west4-a
```

and add to the create command:

```
  --provisioning-model=SPOT --instance-termination-action=STOP \
  --disk=name=warsh-work,device-name=work,mode=rw,auto-delete=no
```

`device-name=work` is not cosmetic: it is the path the startup script looks
for. Without a disk attached, the script works on the boot disk instead.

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

- **A running on-demand instance bills about $20 a day.** Stop it between
  runs; this is the easiest way to lose the credit for nothing.
- A stopped instance bills only for its disks, a few dollars a month.
- Any separate disk bills whether or not the VM runs. Delete it when done.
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
