"""VRSBench download, annotation parsing, uint8 memmap caching, and length-bucketed loading."""

from __future__ import annotations

import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

VRSBENCH_FILES = (
    "Annotations_train.zip",
    "Annotations_val.zip",
    "Images_train.zip",
    "Images_val.zip",
)

# Heuristic opener detector matching VRSBench GoogleEarth / source template sentences.
TEMPLATE_RE = re.compile(
    r"^\s*(?:this|the)\s+(?:high[- ]resolution\s+|satellite\s+|aerial\s+|remote[- ]sensing\s+)*"
    r"image[^.]*?(?:googleearth|google earth|sourced from|taken by|captures|presents|shows|features|depicts)"
    r"[^.]*\.",
    flags=re.IGNORECASE,
)


def download_vrsbench(repo_id: str, data_dir: Path) -> Dict[str, Path]:
    """Download VRSBench zip archives from Hugging Face into ``data_dir``."""
    from huggingface_hub import hf_hub_download

    data_dir.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Path] = {}
    for name in VRSBENCH_FILES:
        files[name] = Path(
            hf_hub_download(repo_id, name, repo_type="dataset", local_dir=str(data_dir))
        )
    return files


def load_annotations(zip_path: Path, include_objects: bool = False):
    """Parse caption annotations (and optionally object class labels) from a VRSBench zip."""
    import pandas as pd

    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if not member.endswith(".json") or member.startswith("__MACOSX/"):
                continue
            payload = json.load(zf.open(member))
            items = payload if isinstance(payload, list) else [payload]
            for item in items:
                if item.get("image") and item.get("caption"):
                    row = {"image_id": item["image"], "caption": str(item["caption"])}
                    if include_objects:
                        objs = item.get("objects") or []
                        classes = [
                            str(o.get("category") or o.get("class") or o.get("name"))
                            for o in objs
                            if isinstance(o, dict)
                            and (o.get("category") or o.get("class") or o.get("name"))
                        ]
                        row["objects"] = list(dict.fromkeys(classes))
                    rows.append(row)
    return pd.DataFrame(rows)


def build_gpt2_tokenizer(decoder_name: str = "gpt2"):
    """Load GPT-2 tokenizer and add a dedicated ``<|pad|>`` token."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(decoder_name)
    tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    return tokenizer


def detect_opener_char_end(caption: str) -> int:
    """Return end character index of a leading template sentence (0 if none detected)."""
    match = TEMPLATE_RE.match(caption or "")
    return match.end() if match else 0


def tokenize_captions(
    captions: Sequence[str],
    tokenizer,
    max_len: int,
    template_weight: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Tokenize captions with BOS/EOS and optional per-token template loss weights."""
    bos = tokenizer.bos_token or ""
    eos = tokenizer.eos_token or ""
    texts = [f"{bos}{c}{eos}" for c in captions]
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="np",
        return_offsets_mapping=(template_weight < 1.0),
    )
    input_ids = enc["input_ids"].astype(np.int64)
    lengths = enc["attention_mask"].sum(axis=1).astype(np.int64)

    token_weights: Optional[np.ndarray] = None
    if template_weight < 1.0:
        token_weights = np.ones_like(input_ids, dtype=np.float32)
        offsets = enc["offset_mapping"]
        bos_len = len(bos)
        for i, caption in enumerate(captions):
            opener_end = detect_opener_char_end(caption)
            if opener_end <= 0:
                continue
            cutoff = bos_len + opener_end
            for j in range(int(lengths[i])):
                start, end = int(offsets[i, j, 0]), int(offsets[i, j, 1])
                if start >= bos_len and end <= cutoff:
                    token_weights[i, j] = float(template_weight)
        # Padding stays zero weight (also ignored via ignore_index=PAD_ID)
        token_weights[enc["attention_mask"] == 0] = 0.0

    return input_ids, lengths, token_weights


def build_image_cache(
    image_ids: Sequence[str],
    zip_path: Path,
    cache_dir: Path,
    name: str,
    image_size: int = 384,
    num_threads: int = 8,
) -> np.ndarray:
    """Decode and resize each unique image once into a uint8 .npy memmap."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{name}_{image_size}.npy"
    if out_path.exists():
        return np.load(out_path, mmap_mode="r")

    with zipfile.ZipFile(zip_path) as zf:
        members = {
            Path(n).name: n
            for n in zf.namelist()
            if not n.endswith("/") and not n.startswith("__MACOSX")
        }
        missing = [img_id for img_id in image_ids if img_id not in members]
        if missing:
            sample = ", ".join(missing[:5])
            raise KeyError(
                f"{len(missing)} image ID(s) missing from {zip_path.name} (first few: {sample})"
            )
        arr = np.lib.format.open_memmap(
            out_path,
            mode="w+",
            dtype=np.uint8,
            shape=(len(image_ids), image_size, image_size, 3),
        )

        def _load(idx: int) -> None:
            raw = zf.read(members[image_ids[idx]])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            arr[idx] = np.asarray(img.resize((image_size, image_size), Image.BILINEAR))

        with ThreadPoolExecutor(num_threads) as pool:
            list(tqdm(pool.map(_load, range(len(image_ids))), total=len(image_ids), desc=f"cache {name}"))
        arr.flush()
    return np.load(out_path, mmap_mode="r")


class CaptionDataset(Dataset):
    """Map-style dataset backed by a uint8 image memmap and tokenized captions."""

    def __init__(
        self,
        images: np.ndarray,
        row2img: np.ndarray,
        token_ids: np.ndarray,
        lengths: np.ndarray,
        token_weights: Optional[np.ndarray] = None,
    ):
        self.images = images
        self.row2img = row2img
        self.token_ids = token_ids
        self.lengths = lengths
        self.token_weights = token_weights

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, idx: int):
        img = torch.from_numpy(np.array(self.images[self.row2img[idx]], copy=True))
        ids = torch.from_numpy(self.token_ids[idx].copy())
        length = int(self.lengths[idx])
        if self.token_weights is None:
            return img, ids, length, None
        return img, ids, length, torch.from_numpy(self.token_weights[idx].copy())


def collate_captions(batch):
    """Trim caption padding to the longest real caption in the batch."""
    imgs, ids, lens, weights = zip(*batch)
    max_len = max(lens)
    stacked_imgs = torch.stack(imgs)
    stacked_ids = torch.stack(ids)[:, :max_len]
    if weights[0] is None:
        return stacked_imgs, stacked_ids, None
    stacked_weights = torch.stack(weights)[:, :max_len]
    return stacked_imgs, stacked_ids, stacked_weights


def make_length_bucketed_batches(
    lengths: Sequence[int],
    batch_size: int,
    seed: int,
    epoch: int = 0,
    chunk_batches: int = 50,
    drop_last: bool = True,
) -> List[List[int]]:
    """Shuffle, sort by length inside chunks of ``chunk_batches``, then shuffle batches."""
    lens = np.asarray(lengths)
    rng = np.random.default_rng(seed + epoch)
    idx = rng.permutation(len(lens))
    chunk_size = max(batch_size, batch_size * chunk_batches)
    chunks = [idx[i : i + chunk_size] for i in range(0, len(idx), chunk_size)]
    idx = np.concatenate([c[np.argsort(lens[c], kind="stable")] for c in chunks])
    batches = [idx[i : i + batch_size].tolist() for i in range(0, len(idx), batch_size)]
    if drop_last:
        batches = [b for b in batches if len(b) == batch_size]
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def make_loader(
    dataset: CaptionDataset,
    batch_size: int,
    seed: int,
    epoch: int,
    num_workers: int = 2,
    pin_memory: bool = False,
) -> DataLoader:
    batches = make_length_bucketed_batches(
        lengths=dataset.lengths, batch_size=batch_size, seed=seed, epoch=epoch
    )
    return DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate_captions,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
