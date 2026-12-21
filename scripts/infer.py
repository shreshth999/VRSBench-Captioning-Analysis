"""CLI entry point for captioning a single image or a directory of images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Caption one image or a directory of images.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/remoteclip_gpt2.yaml",
        help="Path to YAML experiment config.",
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved checkpoint .pt.")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to a single image file or a directory of images.",
    )
    parser.add_argument("--beam-width", type=int, default=None, help="Override decoding beam width.")
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON output file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from src.config import load_config
    from src.infer import caption_paths, collect_image_paths

    cfg = load_config(args.config)
    image_paths = collect_image_paths(Path(args.image))
    if not image_paths:
        raise ValueError(f"No supported images found at: {args.image}")
    captions = caption_paths(
        cfg=cfg,
        checkpoint_path=Path(args.checkpoint),
        image_paths=image_paths,
        beam_width=args.beam_width,
    )
    for img_path, caption in captions.items():
        print(f"{img_path}\n  {caption}\n")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(captions, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
