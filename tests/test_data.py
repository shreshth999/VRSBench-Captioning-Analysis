"""Unit tests for length-bucketed batching, padding trim, opener detection, and config overrides."""

from __future__ import annotations

import zipfile

import numpy as np
import pytest

from src.config import load_config
from src.data import (
    CaptionDataset,
    build_image_cache,
    collate_captions,
    detect_opener_char_end,
    make_length_bucketed_batches,
)


def test_length_bucketed_batches_cover_unique_indices():
    lengths = [5, 50, 12, 48, 7, 45, 9, 60, 15, 42, 6, 55]
    b1 = make_length_bucketed_batches(lengths, batch_size=3, seed=42, epoch=0, chunk_batches=2)
    b2 = make_length_bucketed_batches(lengths, batch_size=3, seed=42, epoch=0, chunk_batches=2)
    assert b1 == b2
    flat = [idx for batch in b1 for idx in batch]
    assert len(flat) == len(lengths)
    assert len(set(flat)) == len(lengths)
    assert all(len(batch) == 3 for batch in b1)


def test_length_bucketed_batches_drop_last():
    lengths = [10, 20, 30, 40, 50]
    batches = make_length_bucketed_batches(lengths, batch_size=2, seed=7, epoch=1, drop_last=True)
    assert len(batches) == 2
    assert all(len(b) == 2 for b in batches)


def test_collate_trims_padding_to_batch_max_len():
    images = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    row2img = np.array([0, 1, 2], dtype=np.int64)
    token_ids = np.zeros((3, 20), dtype=np.int64)
    token_ids[0, :4] = [1, 2, 3, 4]
    token_ids[1, :7] = [1, 2, 3, 4, 5, 6, 7]
    token_ids[2, :5] = [1, 2, 3, 4, 5]
    lengths = np.array([4, 7, 5], dtype=np.int64)
    weights = np.ones((3, 20), dtype=np.float32)

    ds = CaptionDataset(images, row2img, token_ids, lengths, token_weights=weights)
    imgs, ids, w = collate_captions([ds[0], ds[1], ds[2]])
    assert imgs.shape == (3, 8, 8, 3)
    assert ids.shape == (3, 7)
    assert w.shape == (3, 7)

    ds_now = CaptionDataset(images, row2img, token_ids, lengths, token_weights=None)
    imgs2, ids2, w2 = collate_captions([ds_now[0], ds_now[2]])
    assert imgs2.shape == (2, 8, 8, 3)
    assert ids2.shape == (2, 5)
    assert w2 is None


def test_template_opener_detection():
    boiler = "The high-resolution image, sourced from GoogleEarth, shows a baseball field. Grass surrounds it."
    end = detect_opener_char_end(boiler)
    assert end > 0
    assert boiler[:end].endswith(".")

    plain = "Two tennis courts sit beside a curved footpath."
    assert detect_opener_char_end(plain) == 0


def test_config_env_and_cli_overrides(monkeypatch):
    monkeypatch.setenv("VRSBENCH_DATA_DIR", "/tmp/env_data")
    monkeypatch.setenv("VRSBENCH_CACHE_DIR", "/tmp/env_cache")
    cfg = load_config(
        "configs/remoteclip_gpt2.yaml",
        overrides={"paths.data_dir": "/tmp/cli_data", "data.template_weight": 0.25},
    )
    assert cfg.paths.data_dir == "/tmp/cli_data"
    assert cfg.paths.cache_dir == "/tmp/env_cache"
    assert cfg.data.template_weight == 0.25


def test_config_validation_rejects_invalid_values():
    with pytest.raises(ValueError, match="backbone"):
        load_config("configs/remoteclip_gpt2.yaml", overrides={"model.backbone": "bad_backbone"})
    with pytest.raises(ValueError, match="train.lr"):
        load_config("configs/remoteclip_gpt2.yaml", overrides={"train.lr": 0.0})
    with pytest.raises(ValueError, match="train.batch_size"):
        load_config("configs/remoteclip_gpt2.yaml", overrides={"train.batch_size": 0})
    with pytest.raises(ValueError, match="data.max_len"):
        load_config("configs/remoteclip_gpt2.yaml", overrides={"data.max_len": 1})
    with pytest.raises(ValueError, match="eval.eval_samples"):
        load_config("configs/remoteclip_gpt2.yaml", overrides={"eval.eval_samples": 0})


def test_build_image_cache_checks_missing_ids(tmp_path):
    zip_path = tmp_path / "imgs.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("present.png", b"not-a-real-png")
    with pytest.raises(KeyError, match="missing_1.png"):
        build_image_cache(["present.png", "missing_1.png"], zip_path, tmp_path / "cache", "val", 32)
