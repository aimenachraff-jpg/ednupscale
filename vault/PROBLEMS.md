---
tags:
  - problems
  - ednupscale
---

# Problems

Errors actually hit, with the fix. Related: [[PROJECT]] · [[PHASES]]

## P001 — Graphify CLI not installed locally

`graphify` is not on PATH on this Windows machine. Not fatal: the Graphify **MCP
server** is available in the OpenCode session and is the intended interface.
No dataset or weight was downloaded locally (see D016). Repo not indexed yet; index it through
the MCP after the first push.

## P002 — Kaggle cannot clone a private repo anonymously

A private repo needs auth for `git clone`. Fix: fine-grained GitHub token with
read-only *Contents*, stored as the Kaggle secret `GITHUB_TOKEN`; the clone cell
embeds it in the URL for that one command, resets `origin` to the clean URL, and
sanitises error output so the token never lands in logs.

## P003 — Local torch is CPU-only

`torch 2.3.0+cpu` locally. Irrelevant: local jobs are unit tests only. All GPU
work happens on Kaggle; never install a CUDA wheel here.

## P004 — Smoke checkpoint would not load in evaluation

`load_model` rebuilt the architecture from `configs/config.yaml` while the smoke
checkpoint was trained with a smaller width. Load failed with shape mismatches.
Fix: the checkpoint stores its resolved config, and `load_model` builds from
`state["config"]` when present.

## P005 — `cv2.INTER_BILINEAR` does not exist

The resize operator mapped config names directly to OpenCV constants; the real
name is `INTER_LINEAR`. Fix: explicit `{area, bilinear, bicubic}` map.

## P006 — Dataset passed the full config to the degradation pipeline

`KeyError: 'tiers'`: the dataset forwarded the whole config instead of the
`degradation` section. Fix: store `cfg["degradation"]` and pass that.

## P007 — `itertools.cycle` cached every batch (would OOM Kaggle RAM)

The train loop cycled the loader with `itertools.cycle`, which keeps every batch
it yields: ~3.4 GB of float tensors after one epoch at batch 8 / 256 px. Fix:
recreate the iterator on `StopIteration`. Also saves `latest.pt` when the time
budget ends, instead of returning with an older checkpoint.

## P008 — Kaggle kernel slug did not resolve to the requested id

Pushing id `.../ednupscale-train-a` with title "ednupscale train A_unet" made
Kaggle create `ednupscale-train-a-unet` (title wins). Fix: the default slug now
matches the title. The CLI also has no cancel command and the account allows 2
concurrent GPU sessions, so a fix can only be pushed when a slot frees.

## P009 — Script kernel started before `/kaggle/input` was populated

Both training kernels (A v3, B v1) failed **2.3 s** after start with
`FileNotFoundError: code dataset missing at /kaggle/input/ednupscale-code`,
while `kaggle kernels pull -m` showed both datasets attached and the dataset was
`ready`. Script kernels start before the dataset mount is visible. Fix: the
runner now polls `/kaggle/input` for up to 5 minutes, searches any mounted folder
(or zip) containing `ednupscale/data/select.py`, and logs the directory listing on every
failed attempt so a real mount problem is diagnosable from `run.log`. A notebook
kernel variant is staged as a fallback (`--kernel-type notebook`).

## P010 — Training hung for 11 h on random reads from the dataset mount

Run v5 prepared everything correctly (`109,971 images, train 109,671, val 300`,
grid written, 300 metadata rows), printed `model: A_unet ... device: cuda`, then
produced **no output at all** until Kaggle killed the session at the 12 h limit
(`CANCEL_ACKNOWLEDGED`). The only new thing on the path was the training loader
reading random files straight off the read-only dataset mount. Fixes:

- default `data.pool: local`: copy a deterministic ~12k-image subset to `/tmp`
  (root filesystem, not collected) with header-only dimension checks and a byte
  copy — no decode, no re-encode, minutes instead of an hour;
- `/tmp` chosen because the measured box has no usable `/kaggle/temp`;
- `heartbeat_steps`: log every step for the first 10 steps, with the data wait;
- `stall_minutes: 20` watchdog thread that aborts the process if no step
  completes, so a hung read costs minutes and still writes the log;
- preflight of 5 real samples before the first optimizer step.

## P011 — DataLoader workers deadlocked under fork (P010's real cause)

v6 answered the I/O question: the 12k local pool copied in 1499 s and
`preflight: 5 samples in 0.2s` proved reads were fast, split 11700/300 — then the
first **batch** never arrived and the watchdog aborted at 20.5 min. The hang was
in the worker processes, not in the data.

Fix: `spawn` start method for the loader (`train.loader_start_method`, torch 2.11
on this image), plus `train.first_batch_timeout_s: 240` — if workers still never
deliver, the loader is rebuilt with `num_workers=0` and training continues
in-process. The run log states which path was used.

## P012 — `kaggle models update` rejects `provenanceSources` in its FieldMask

Updating model metadata failed with `Fail to parse FieldMask: Path name
"provenance_sources" ... must not contain "_"s` (the CLI/SDK puts the snake_case
name in a camelCase FieldMask). That is why the first publish of B left the
public model page on A's card. Fix in `scripts/publish_kaggle.py`: batch updates
use the CLI with `provenanceSources` temporarily cleared (provenance was set at
creation and is kept server-side), then the staged file is restored. Instance
metadata is re-pushed on every publish. Separate limitation: model tags are not
writable through the public CLI/API (`ApiUpdateModelRequest` has no tags field);
tags work on datasets only.
