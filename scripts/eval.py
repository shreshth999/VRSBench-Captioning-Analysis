"""CLI entry point for validation evaluation and grounding_test perturbations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a VRSBench captioner checkpoint.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/remoteclip_gpt2.yaml",
        help="Path to YAML experiment config.",
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved checkpoint .pt.")
    parser.add_argument("--data-dir", type=str, default=None, help="Override paths.data_dir.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override paths.cache_dir.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override paths.output_dir.")
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=None,
        help="Number of validation images to evaluate (use 0 for full val set).",
    )
    parser.add_argument("--beam-width", type=int, default=None, help="Override decoding beam width.")
    parser.add_argument(
        "--grounding-test",
        action="store_true",
        help="Run grounding_test normal, shuffled, and blank visual-input stress tests.",
    )
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON output file path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch

    from src.config import ensure_dirs, load_config, set_seed
    from src.data import build_gpt2_tokenizer, build_image_cache, download_vrsbench, load_annotations
    from src.eval import evaluate_validation, run_grounding_test
    from src.metrics import BertPhraseEmbedder
    from src.model import build_captioner

    eval_samples = None if args.eval_samples == 0 else args.eval_samples
    overrides = {
        "paths.data_dir": args.data_dir,
        "paths.cache_dir": args.cache_dir,
        "paths.output_dir": args.output_dir,
        "eval.beam_width": args.beam_width,
    }
    if args.eval_samples is not None:
        overrides["eval.eval_samples"] = eval_samples
    cfg = load_config(args.config, overrides=overrides)
    set_seed(cfg.seed)
    data_dir, cache_dir, output_dir = ensure_dirs(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.train.use_amp and device.type == "cuda")

    files = download_vrsbench(cfg.data.hf_repo_id, data_dir)
    val_df = load_annotations(files["Annotations_val.zip"], include_objects=args.grounding_test)
    val_refs = val_df.groupby("image_id")["caption"].apply(list).to_dict()
    val_objects = None
    if args.grounding_test and "objects" in val_df.columns:
        val_objects = val_df.groupby("image_id")["objects"].apply(
            lambda lists: list(dict.fromkeys(o for lst in lists for o in lst))
        ).to_dict()

    val_img_ids = list(dict.fromkeys(val_df["image_id"]))
    val_images = build_image_cache(
        val_img_ids, files["Images_val.zip"], cache_dir, "val", cfg.data.image_size
    )

    tokenizer = build_gpt2_tokenizer(cfg.model.decoder_name)
    model = build_captioner(
        tokenizer=tokenizer,
        backbone=cfg.model.backbone,
        remoteclip_repo_id=cfg.model.remoteclip_repo_id,
        remoteclip_filename=cfg.model.remoteclip_filename,
        decoder_name=cfg.model.decoder_name,
        proj_hidden=cfg.model.proj_hidden,
        encoder_size=cfg.data.encoder_size,
        label_smoothing=cfg.train.label_smoothing,
        max_len=cfg.data.max_len,
        assert_trainable_params=cfg.model.assert_trainable_params,
    ).to(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(state)

    embedder = BertPhraseEmbedder(cfg.eval.bert_model_name, device=device)

    if args.grounding_test:
        results = run_grounding_test(
            model=model,
            val_images=val_images,
            val_img_ids=val_img_ids,
            val_refs=val_refs,
            tokenizer=tokenizer,
            embedder=embedder,
            device=device,
            eval_samples=cfg.eval.eval_samples,
            seed=cfg.seed,
            batch_size=cfg.eval.eval_batch_size,
            use_amp=use_amp,
            beam_width=cfg.eval.beam_width,
            no_repeat_ngram_size=cfg.eval.no_repeat_ngram_size,
            repetition_penalty=cfg.eval.repetition_penalty,
            length_penalty=cfg.eval.length_penalty,
            length_alpha=cfg.eval.length_alpha,
            val_objects=val_objects,
        )
    else:
        results = evaluate_validation(
            model=model,
            val_images=val_images,
            val_img_ids=val_img_ids,
            val_refs=val_refs,
            tokenizer=tokenizer,
            embedder=embedder,
            device=device,
            eval_samples=cfg.eval.eval_samples,
            seed=cfg.seed,
            batch_size=cfg.eval.eval_batch_size,
            use_amp=use_amp,
            beam_width=cfg.eval.beam_width,
            no_repeat_ngram_size=cfg.eval.no_repeat_ngram_size,
            repetition_penalty=cfg.eval.repetition_penalty,
            length_penalty=cfg.eval.length_penalty,
            length_alpha=cfg.eval.length_alpha,
        )

    print(json.dumps(results, indent=2))
    out_path = Path(args.out_json) if args.out_json else output_dir / (
        "grounding_test_results.json" if args.grounding_test else "eval_results.json"
    )
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
