"""Single-image and directory caption inference using trained trainable weights."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

from src.config import ExperimentConfig
from src.data import build_gpt2_tokenizer
from src.eval import generate_captions
from src.model import build_captioner

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_image_array(path: Path, image_size: int = 384) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img.resize((image_size, image_size), Image.BILINEAR), dtype=np.uint8)


def caption_paths(
    cfg: ExperimentConfig,
    checkpoint_path: Path,
    image_paths: List[Path],
    beam_width: int | None = None,
) -> Dict[str, str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.train.use_amp and device.type == "cuda")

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

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(state)

    arrays = [load_image_array(p, image_size=cfg.data.image_size) for p in image_paths]
    captions = generate_captions(
        model=model,
        images=arrays,
        tokenizer=tokenizer,
        device=device,
        batch_size=cfg.eval.eval_batch_size,
        use_amp=use_amp,
        beam_width=beam_width if beam_width is not None else cfg.eval.beam_width,
        no_repeat_ngram_size=cfg.eval.no_repeat_ngram_size,
        repetition_penalty=cfg.eval.repetition_penalty,
        length_penalty=cfg.eval.length_penalty,
        desc="Captioning",
    )
    return {str(p): c for p, c in zip(image_paths, captions)}


def collect_image_paths(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Image path or directory not found: {target}")
