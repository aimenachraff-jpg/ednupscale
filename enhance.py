#!/usr/bin/env python
"""Backward-compatible wrapper around ``ednupscale.cli``.

    python enhance.py --input photo.jpg --output out/
    python enhance.py --input photos/ --output out/ --model B_swinir
"""

from __future__ import annotations

import sys

from ednupscale.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
