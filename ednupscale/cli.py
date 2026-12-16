"""Command-line entry point for ``ednupscale`` / ``python -m ednupscale``."""

from __future__ import annotations

import argparse

from ednupscale._version import __version__
from ednupscale.enhance import restore_images


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ednupscale",
        description="Blind image restoration (tiled inference, same output size)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--input", required=True, help="image file or folder")
    parser.add_argument("--output", required=True, help="output folder")
    parser.add_argument("--model", default="A_unet", help="checkpoint/model key (A_unet, B_swinir)")
    parser.add_argument("--ckpt", default=None, help="checkpoint path (default from config paths.checkpoint_dir)")
    parser.add_argument("--config", default=None, help="YAML config path (default configs/config.yaml)")
    parser.add_argument("--profile", default=None, help="hardware profile override")
    parser.add_argument("--tile", type=int, default=None, help="tile size in pixels")
    parser.add_argument("--overlap", type=int, default=None, help="tile overlap in pixels")
    parser.add_argument("--tta", default=None, choices=["none", "rot90", "rot90_flip"])
    parser.add_argument("--fp32", action="store_true", help="disable fp16 on GPU")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    restore_images(
        args.input,
        args.output,
        model_name=args.model,
        checkpoint=args.ckpt,
        config_path=args.config,
        profile=args.profile,
        tile_size=args.tile,
        overlap=args.overlap,
        tta=args.tta,
        fp16=not args.fp32,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
