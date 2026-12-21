"""Validation evaluation and grounding_test image-dependence perturbation runner."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm.auto import tqdm

from src.metrics import (
    BertPhraseEmbedder,
    compute_bert_bleu4,
    compute_object_mention_recall,
)


def decode_sequences(sequences: Sequence[Sequence[int]], tokenizer) -> List[str]:
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    decoded: List[str] = []
    for seq in sequences:
        tokens = list(seq)[1:]  # drop BOS
        if eos_id in tokens:
            tokens = tokens[: tokens.index(eos_id)]
        decoded.append(
            tokenizer.decode([t for t in tokens if t != pad_id], skip_special_tokens=True).strip()
        )
    return decoded


def select_eval_indices(
    n_val: int,
    eval_samples: Optional[int],
    seed: int = 42,
) -> np.ndarray:
    if eval_samples is None or eval_samples >= n_val:
        return np.arange(n_val)
    return np.sort(
        np.random.default_rng(seed).choice(np.arange(n_val), size=eval_samples, replace=False)
    )


def generate_captions(
    model,
    images: Sequence[np.ndarray],
    tokenizer,
    device: torch.device,
    batch_size: int = 16,
    use_amp: bool = True,
    beam_width: int = 4,
    no_repeat_ngram_size: int = 0,
    repetition_penalty: float = 1.0,
    length_penalty: float = 1.0,
    desc: str = "Generating",
) -> List[str]:
    model.eval()
    candidates: List[str] = []
    amp_enabled = use_amp and device.type == "cuda"
    for start in tqdm(range(0, len(images), batch_size), desc=desc, leave=False):
        batch = np.stack(images[start : start + batch_size])
        x = torch.from_numpy(batch).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            out = model.generate(
                x,
                beam_width=beam_width,
                no_repeat_ngram_size=no_repeat_ngram_size,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
            )
        candidates.extend(decode_sequences(out.cpu().tolist(), tokenizer))
    return candidates


def evaluate_validation(
    model,
    val_images: np.ndarray,
    val_img_ids: Sequence[str],
    val_refs: Dict[str, List[str]],
    tokenizer,
    embedder: BertPhraseEmbedder,
    device: torch.device,
    eval_samples: Optional[int] = 512,
    seed: int = 42,
    batch_size: int = 16,
    use_amp: bool = True,
    beam_width: int = 4,
    no_repeat_ngram_size: int = 0,
    repetition_penalty: float = 1.0,
    length_penalty: float = 1.0,
    length_alpha: float = 0.5,
    val_objects: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, object]:
    eval_idx = select_eval_indices(len(val_img_ids), eval_samples, seed=seed)
    imgs = [np.array(val_images[i], copy=False) for i in eval_idx]
    candidates = generate_captions(
        model=model,
        images=imgs,
        tokenizer=tokenizer,
        device=device,
        batch_size=batch_size,
        use_amp=use_amp,
        beam_width=beam_width,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repetition_penalty=repetition_penalty,
        length_penalty=length_penalty,
    )
    references = [val_refs[val_img_ids[i]] for i in eval_idx]
    details = compute_bert_bleu4(
        candidates, references, embed_fn=embedder, alpha=length_alpha, return_details=True
    )
    result: Dict[str, object] = {
        "n_samples": int(len(eval_idx)),
        **details,
        "mean_gen_len": float(np.mean([len(c.split()) for c in candidates])) if candidates else 0.0,
        "empty_pct": float(np.mean([len(c.strip()) == 0 for c in candidates]) * 100.0)
        if candidates
        else 0.0,
    }
    if val_objects is not None:
        obj_lists = [val_objects.get(val_img_ids[i], []) for i in eval_idx]
        result["object_mention"] = compute_object_mention_recall(candidates, obj_lists)
    result["samples"] = [
        {"image_id": val_img_ids[i], "generated": c, "reference": r[0]}
        for i, c, r in zip(eval_idx[:5], candidates[:5], references[:5])
    ]
    return result


def run_grounding_test(
    model,
    val_images: np.ndarray,
    val_img_ids: Sequence[str],
    val_refs: Dict[str, List[str]],
    tokenizer,
    embedder: BertPhraseEmbedder,
    device: torch.device,
    eval_samples: Optional[int] = 512,
    seed: int = 42,
    batch_size: int = 16,
    use_amp: bool = True,
    beam_width: int = 4,
    no_repeat_ngram_size: int = 0,
    repetition_penalty: float = 1.0,
    length_penalty: float = 1.0,
    length_alpha: float = 0.5,
    val_objects: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Dict[str, object]]:
    """Run grounding_test normal / shuffled / blank visual-input stress tests."""
    eval_idx = select_eval_indices(len(val_img_ids), eval_samples, seed=seed)
    references = [val_refs[val_img_ids[i]] for i in eval_idx]
    normal_imgs = [np.array(val_images[i], copy=False) for i in eval_idx]

    # Deterministic derangement-like shuffle
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(normal_imgs))
    if len(perm) > 1:
        for idx in range(len(perm)):
            if perm[idx] == idx:
                swap = (idx + 1) % len(perm)
                perm[idx], perm[swap] = perm[swap], perm[idx]
    shuffled_imgs = [normal_imgs[p] for p in perm]
    blank_imgs = [np.zeros_like(img) for img in normal_imgs]

    conditions = {
        "normal": normal_imgs,
        "shuffled_image": shuffled_imgs,
        "blank_image": blank_imgs,
    }
    summary: Dict[str, Dict[str, object]] = {}
    for cond_name, imgs in conditions.items():
        cands = generate_captions(
            model=model,
            images=imgs,
            tokenizer=tokenizer,
            device=device,
            batch_size=batch_size,
            use_amp=use_amp,
            beam_width=beam_width,
            no_repeat_ngram_size=no_repeat_ngram_size,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            desc=f"grounding_test ({cond_name})",
        )
        details = compute_bert_bleu4(
            cands, references, embed_fn=embedder, alpha=length_alpha, return_details=True
        )
        entry: Dict[str, object] = {
            "n_samples": int(len(eval_idx)),
            **details,
            "mean_gen_len": float(np.mean([len(c.split()) for c in cands])) if cands else 0.0,
        }
        if val_objects is not None:
            obj_lists = [val_objects.get(val_img_ids[i], []) for i in eval_idx]
            entry["object_mention"] = compute_object_mention_recall(cands, obj_lists)
        summary[cond_name] = entry
    return summary
