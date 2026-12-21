"""Training loop with per-epoch validation, run snapshotting, and best-checkpoint saving."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from src.config import ExperimentConfig, ensure_dirs, set_seed
from src.data import (
    CaptionDataset,
    build_gpt2_tokenizer,
    build_image_cache,
    download_vrsbench,
    load_annotations,
    make_length_bucketed_batches,
    make_loader,
    tokenize_captions,
)
from src.eval import evaluate_validation
from src.metrics import BertPhraseEmbedder
from src.model import build_captioner, count_parameters

logger = logging.getLogger(__name__)


def build_lr_lambda(total_steps: int, warmup_steps: int, min_lr_ratio: float):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def _git_commit_hash() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _write_run_snapshot(
    output_dir: Path,
    cfg: ExperimentConfig,
    device: torch.device,
    n_total: int,
    n_train: int,
) -> None:
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False),
        encoding="utf-8",
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_hash(),
        "torch_version": torch.__version__,
        "device": str(device),
        "gpu_name": gpu_name,
        "seed": cfg.seed,
        "total_params": n_total,
        "trainable_params": n_train,
    }
    (output_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _append_metrics(jsonl_path: Path, csv_path: Path, row: Dict[str, object]) -> None:
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_training(cfg: ExperimentConfig) -> Path:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    set_seed(cfg.seed)
    data_dir, cache_dir, output_dir = ensure_dirs(cfg)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_amp = bool(cfg.train.use_amp and use_cuda)
    logger.info("Device: %s | AMP: %s | Backbone: %s", device, use_amp, cfg.model.backbone)

    files = download_vrsbench(cfg.data.hf_repo_id, data_dir)
    train_df = load_annotations(files["Annotations_train.zip"])
    val_df = load_annotations(files["Annotations_val.zip"])
    logger.info("Train captions: %d | Val captions: %d", len(train_df), len(val_df))

    tokenizer = build_gpt2_tokenizer(cfg.model.decoder_name)
    train_ids, train_lens, train_weights = tokenize_captions(
        captions=train_df["caption"].tolist(),
        tokenizer=tokenizer,
        max_len=cfg.data.max_len,
        template_weight=cfg.data.template_weight,
    )
    val_refs = val_df.groupby("image_id")["caption"].apply(list).to_dict()

    train_img_ids = list(dict.fromkeys(train_df["image_id"]))
    val_img_ids = list(dict.fromkeys(val_df["image_id"]))
    train_images = build_image_cache(
        train_img_ids, files["Images_train.zip"], cache_dir, "train", cfg.data.image_size
    )
    val_images = build_image_cache(
        val_img_ids, files["Images_val.zip"], cache_dir, "val", cfg.data.image_size
    )
    img_index = {img_id: idx for idx, img_id in enumerate(train_img_ids)}
    train_row2img = np.array([img_index[k] for k in train_df["image_id"]], dtype=np.int64)
    dataset = CaptionDataset(train_images, train_row2img, train_ids, train_lens, train_weights)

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
    n_total, n_train = count_parameters(model)
    logger.info("Total params: %.2fM | Trainable: %s", n_total / 1e6, f"{n_train:,}")

    _write_run_snapshot(output_dir, cfg, device, n_total, n_train)

    decay = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
        fused=use_cuda,
    )
    trainable = decay + no_decay
    batches_per_epoch = len(
        make_length_bucketed_batches(dataset.lengths, cfg.train.batch_size, cfg.seed, epoch=0)
    )
    total_steps = math.ceil(batches_per_epoch / cfg.train.grad_accum) * cfg.train.num_epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, build_lr_lambda(total_steps, cfg.train.warmup_steps, cfg.train.min_lr_ratio)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    embedder = BertPhraseEmbedder(cfg.eval.bert_model_name, device=device)

    jsonl_path = output_dir / "metrics.jsonl"
    csv_path = output_dir / "metrics.csv"
    best_path = output_dir / "best_checkpoint.pt"
    last_path = output_dir / "last_checkpoint.pt"
    best_bb4 = -1.0

    for epoch in range(cfg.train.num_epochs):
        model.train()
        loader = make_loader(
            dataset=dataset,
            batch_size=cfg.train.batch_size,
            seed=cfg.seed,
            epoch=epoch,
            num_workers=cfg.data.num_workers,
            pin_memory=use_cuda,
        )
        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{cfg.train.num_epochs}", leave=False)
        for step, (x, caps, tok_w) in enumerate(pbar):
            x = x.to(device, non_blocking=True)
            caps = caps.to(device, non_blocking=True)
            tok_w = tok_w.to(device, non_blocking=True) if tok_w is not None else None

            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(x, caps, token_weights=tok_w)
            scaler.scale(loss / cfg.train.grad_accum).backward()

            if (step + 1) % cfg.train.grad_accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, cfg.train.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            running_loss += float(loss.item())
            if step % 25 == 0:
                pbar.set_postfix(loss=f"{running_loss / (step + 1):.4f}")

        train_loss = running_loss / max(1, len(loader))
        eval_res = evaluate_validation(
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
        dev_bb4 = float(eval_res["bert_bleu4"])
        elapsed = time.time() - t0
        row = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "dev_bb4": round(dev_bb4, 6),
            "p1": round(float(eval_res["p1"]), 6),
            "p2": round(float(eval_res["p2"]), 6),
            "p3": round(float(eval_res["p3"]), 6),
            "p4": round(float(eval_res["p4"]), 6),
            "lp": round(float(eval_res["lp"]), 6),
            "mean_gen_len": round(float(eval_res["mean_gen_len"]), 2),
            "empty_pct": round(float(eval_res["empty_pct"]), 2),
            "lr": float(scheduler.get_last_lr()[0]),
            "seconds": round(elapsed, 1),
        }
        _append_metrics(jsonl_path, csv_path, row)
        logger.info(
            "Epoch %2d/%d | train loss %.4f | dev BB4 %.4f (P1 %.3f P4 %.3f) | %.0fs",
            epoch + 1,
            cfg.train.num_epochs,
            train_loss,
            dev_bb4,
            row["p1"],
            row["p4"],
            elapsed,
        )

        ckpt = {
            "epoch": epoch + 1,
            "dev_bb4": dev_bb4,
            "config": cfg.to_dict(),
            "trainable_state_dict": model.trainable_state_dict(),
        }
        torch.save(ckpt, last_path)
        if dev_bb4 > best_bb4:
            best_bb4 = dev_bb4
            torch.save(ckpt, best_path)
            logger.info("Saved new best checkpoint to %s (dev BB4 %.4f)", best_path, best_bb4)

    logger.info("Training complete. Best dev BB4: %.4f | Checkpoint: %s", best_bb4, best_path)
    return best_path
