"""YAML configuration loader, path overrides, and deterministic seeding."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


@dataclass
class PathsConfig:
    data_dir: str = "./data"
    cache_dir: str = "./cache"
    output_dir: str = "./outputs"


@dataclass
class DataConfig:
    hf_repo_id: str = "xiang709/VRSBench"
    image_size: int = 384
    encoder_size: int = 224
    max_len: int = 72
    num_workers: int = 2
    template_weight: float = 1.0


@dataclass
class ModelConfig:
    backbone: str = "remoteclip_vit_b32"
    remoteclip_repo_id: str = "chendelong/RemoteCLIP"
    remoteclip_filename: str = "RemoteCLIP-ViT-B-32.pt"
    decoder_name: str = "gpt2"
    proj_hidden: int = 576
    assert_trainable_params: Optional[int] = 29_252_928


@dataclass
class TrainConfig:
    num_epochs: int = 10
    batch_size: int = 32
    grad_accum: int = 2
    lr: float = 5e-5
    weight_decay: float = 1e-2
    warmup_steps: int = 300
    min_lr_ratio: float = 0.05
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.1
    use_amp: bool = True


@dataclass
class EvalConfig:
    eval_samples: Optional[int] = 512
    eval_batch_size: int = 16
    bert_model_name: str = "bert-base-uncased"
    beam_width: int = 4
    no_repeat_ngram_size: int = 0
    repetition_penalty: float = 1.0
    length_penalty: float = 1.0
    length_alpha: float = 0.5


@dataclass
class ExperimentConfig:
    seed: int = 42
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


SUPPORTED_BACKBONES = (
    "remoteclip_vit_b32",
    "openai_clip_vit_b32",
    "openai_clip_vit_b16",
)


def validate_config(cfg: ExperimentConfig) -> None:
    """Validate configuration fields upfront before downloading data or weights."""
    if cfg.model.backbone not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported model.backbone '{cfg.model.backbone}'. "
            f"Choose from: {list(SUPPORTED_BACKBONES)}"
        )
    if not (0.0 <= cfg.data.template_weight <= 1.0):
        raise ValueError(
            f"data.template_weight must be in [0.0, 1.0], got {cfg.data.template_weight}"
        )
    if cfg.train.lr <= 0:
        raise ValueError(f"train.lr must be > 0, got {cfg.train.lr}")
    if cfg.train.batch_size < 1:
        raise ValueError(f"train.batch_size must be >= 1, got {cfg.train.batch_size}")
    if cfg.train.grad_accum < 1:
        raise ValueError(f"train.grad_accum must be >= 1, got {cfg.train.grad_accum}")
    if cfg.train.num_epochs < 1:
        raise ValueError(f"train.num_epochs must be >= 1, got {cfg.train.num_epochs}")
    if cfg.data.max_len < 2:
        raise ValueError(f"data.max_len must be >= 2, got {cfg.data.max_len}")
    if cfg.eval.eval_samples is not None and cfg.eval.eval_samples < 1:
        raise ValueError(
            f"eval.eval_samples must be null or >= 1, got {cfg.eval.eval_samples}"
        )


def _merge_section(cls, raw: Optional[Dict[str, Any]]):
    values = raw or {}
    valid = {f.name for f in cls.__dataclass_fields__.values()}
    unknown = set(values) - valid
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def load_config(
    config_path: str | Path,
    overrides: Optional[Dict[str, Any]] = None,
) -> ExperimentConfig:
    """Load YAML config and apply env-var and explicit CLI overrides."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    cfg = ExperimentConfig(
        seed=int(raw.get("seed", 42)),
        paths=_merge_section(PathsConfig, raw.get("paths")),
        data=_merge_section(DataConfig, raw.get("data")),
        model=_merge_section(ModelConfig, raw.get("model")),
        train=_merge_section(TrainConfig, raw.get("train")),
        eval=_merge_section(EvalConfig, raw.get("eval")),
    )

    # Environment variable overrides
    if os.environ.get("VRSBENCH_DATA_DIR"):
        cfg.paths.data_dir = os.environ["VRSBENCH_DATA_DIR"]
    if os.environ.get("VRSBENCH_CACHE_DIR"):
        cfg.paths.cache_dir = os.environ["VRSBENCH_CACHE_DIR"]
    if os.environ.get("VRSBENCH_OUTPUT_DIR"):
        cfg.paths.output_dir = os.environ["VRSBENCH_OUTPUT_DIR"]

    # Explicit overrides (e.g., from CLI flags)
    if overrides:
        for key, value in overrides.items():
            if value is None:
                continue
            if "." in key:
                section_name, field_name = key.split(".", 1)
                section = getattr(cfg, section_name)
                if not hasattr(section, field_name):
                    raise ValueError(f"Unknown override key: {key}")
                setattr(section, field_name, value)
            else:
                if not hasattr(cfg, key):
                    raise ValueError(f"Unknown override key: {key}")
                setattr(cfg, key, value)

    validate_config(cfg)
    return cfg


def ensure_dirs(cfg: ExperimentConfig) -> tuple[Path, Path, Path]:
    """Create configured data, cache, and output directories."""
    data_dir = Path(cfg.paths.data_dir)
    cache_dir = Path(cfg.paths.cache_dir)
    output_dir = Path(cfg.paths.output_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, cache_dir, output_dir


def set_seed(seed: int) -> None:
    """Apply deterministic seeding across Python, NumPy, and PyTorch (CPU/CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
