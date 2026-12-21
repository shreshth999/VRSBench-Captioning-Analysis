"""CLI entry point for training RemoteCLIP/CLIP + GPT-2 cross-attention on VRSBench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VRSBench captioner.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/remoteclip_gpt2.yaml",
        help="Path to YAML experiment config.",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Override paths.data_dir.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override paths.cache_dir.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override paths.output_dir.")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.num_epochs.")
    parser.add_argument("--backbone", type=str, default=None, help="Override model.backbone.")
    parser.add_argument(
        "--template-weight",
        type=float,
        default=None,
        help="Override data.template_weight (1.0 = uniform loss).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from src.config import load_config
    from src.train import run_training

    overrides = {
        "seed": args.seed,
        "paths.data_dir": args.data_dir,
        "paths.cache_dir": args.cache_dir,
        "paths.output_dir": args.output_dir,
        "train.num_epochs": args.epochs,
        "model.backbone": args.backbone,
        "data.template_weight": args.template_weight,
    }
    cfg = load_config(args.config, overrides=overrides)
    run_training(cfg)


if __name__ == "__main__":
    main()
