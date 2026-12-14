---
tags:
  - project
  - ednupscale
phase: 0
status: awaiting-approval
repo: https://github.com/aimenachraff-jpg/ednupscale
---

# ednupscale — project

**Objective**
Restore a degraded image (blur, noise, JPEG, resampling, colour shifts, banding)
with one PyTorch model that returns an image at the **same size** as the input,
without any real clean/degraded pair. Supervision is purely synthetic and
**second-order**: the degradation chain is applied twice with different random
parameters before the image is used as input.

**Scope**
Phases 0–8 of the brief: setup → clean dataset → split → degradation pipeline →
loader → two models → evaluation → inference → optional extras.
Everything heavy runs on Kaggle; this repo holds code, configs, docs and small
result files. See [[PHASES]] for status.

**Honest limitations**
- Lost detail cannot be recovered exactly; the model can only estimate a
  plausible clean image.
- It may **hallucinate plausible textures**, especially faces, text and fine
  repeated patterns. Output is not evidence of the original scene.
- Synthetic degradation does not cover every real camera/compression pipeline.
- Real photos have no ground truth: they are judged visually, not by PSNR.
  See [[DATASET]] and [[EXPERIMENTS]].

**Current status**
Phases 1–7 implemented. Locally verified: 65 unit tests, a 12-step CPU smoke run
for both models, evaluation and tiled inference on smoke checkpoints. Nothing has
run on the real dataset yet. Phase 1 (collector) has never executed.

**Next step**
Run the Phase 0 hardware kernel through the Kaggle API, then collect the dataset,
split it, and train A and B with the real split.

**Repository**
`https://github.com/aimenachraff-jpg/ednupscale` (private, branch `main`).
Local root: `C:\aymen\master 2\ednupscale`.

**Memory**
This vault is committed with the repo. The personal brain mirror lives at
`C:\aymen\obsidian\Projects\ednupscale\` and is generated — never edited by hand.

**Graphify**
Status: the Graphify **MCP server** is available in the OpenCode session; no
Graphify CLI is installed on this machine and nothing was installed for this
project. The repo is not indexed yet — a graph is built per repository after the
first push.

Usage (no local install):
1. `graphify_list_repositories` → confirm `ednupscale` / its readiness.
2. Index the repo through the MCP repository flow (owner/name:
   `aimenachraff-jpg/ednupscale`).
3. After each phase, refresh the graph and query definitions/callers instead of
   grepping.
If the graph is unavailable, the vault remains the source of truth. See
[[PROBLEMS]] entry P001.
