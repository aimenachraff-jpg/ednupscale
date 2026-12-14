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
