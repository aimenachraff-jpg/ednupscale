# Kaggle run book

Everything heavy runs on Kaggle. This machine only holds code and docs.

## One-time setup

1. Create a **private** GitHub repo (done locally with `gh`).
2. Create a Kaggle **Secret** named `GITHUB_TOKEN`:
   - Kaggle → your avatar → **Settings** → **API** → *Create New Token* is for
     the Kaggle API, not GitHub.
   - For the GitHub token: GitHub → Settings → Developer settings →
     Personal access tokens → Fine-grained token → **read-only contents** on
     `ednupscale`. Paste it into Kaggle → Add-ons → Secrets → name
     `GITHUB_TOKEN`.
3. In the notebook: **Settings → Internet on**, **Accelerator → GPU T4 x2**
   (or P100), **Persistence → Files only** is not needed: the repo is re-cloned
   every session and checkpoints live in `/kaggle/working`.

Never paste the token into a cell and never commit it.

## Cell 1 — clone or pull the repo

```python
import os, pathlib, subprocess

OWNER = "aimenachraff-jpg"
REPO = "ednupscale"
BRANCH = "main"
WORK = pathlib.Path("/kaggle/working") / REPO


def github_token() -> str:
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception:
        return os.environ.get("GITHUB_TOKEN", "")


def sanitize(message: str, secret: str) -> str:
    return message.replace(secret, "***") if secret else message


token = github_token()
auth = f"x-access-token:{token}@" if token else ""
remote = f"https://{auth}github.com/{OWNER}/{REPO}.git"

try:
    if not (WORK / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", remote, str(WORK)], check=True)
        clean = f"https://github.com/{OWNER}/{REPO}.git"
        subprocess.run(["git", "-C", str(WORK), "remote", "set-url", "origin", clean], check=True)
    else:
        subprocess.run(["git", "-C", str(WORK), "pull", remote, BRANCH, "--ff-only"], check=True)
except subprocess.CalledProcessError as exc:
    raise RuntimeError(sanitize(str(exc), token)) from None

head = subprocess.check_output(
    ["git", "-C", str(WORK), "rev-parse", "--short", "HEAD"], text=True
).strip()
print("repo:", WORK)
print("head:", head)
print("token present:", bool(token))
```

## Cell 2 — verify the environment (no installs)

```python
import importlib, sys

required = ["numpy", "PIL", "cv2", "yaml", "torch", "torchvision", "skimage"]
missing = []
for name in required:
    found = importlib.util.find_spec(name) is not None
    print(f"{name:12s}", "ok" if found else "MISSING")
    if not found:
        missing.append(name)

import torch
print("python", sys.version.split()[0])
print("torch ", torch.__version__, "| cuda", torch.version.cuda,
      "| gpus", torch.cuda.device_count())
if missing:
    print("install on Kaggle only if needed:", "pip install -q", *missing)
```

## Cell 3 — Phase 0 hardware report

```python
import subprocess, sys
subprocess.run([sys.executable, "/kaggle/working/ednupscale/kaggle/phase0_hardware.py"], check=True)
```

Paste the full output back. It writes nothing and contains no secrets.

## Later phases (not implemented yet)

Each phase adds one cell in `kaggle/run.ipynb`:

| Phase | Entry point (planned) |
| --- | --- |
| 1 | `python -m ednupscale.data.collect --config configs/config.yaml` |
| 2 | `python -m ednupscale.data.split` |
| 3 | `python -m ednupscale.degradations.preview --grid 20` |
| 4 | `pytest tests -q` |
| 5 | `python -m ednupscale.train.run --model A_unet` / `B_swinir` |
| 6 | `python -m ednupscale.metrics.evaluate --ckpt ...` |
| 7 | `python enhance.py --input ... --output ...` |
