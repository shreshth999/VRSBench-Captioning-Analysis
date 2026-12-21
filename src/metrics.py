"""BERT-BLEU4 (P1-P4, LP) and grounding_test object-mention recall metrics."""

from __future__ import annotations

import math
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize_text(text: str) -> List[str]:
    return TOKEN_RE.findall(str(text).lower())


def unique_ngrams(tokens: Sequence[str], n: int) -> List[str]:
    if len(tokens) < n:
        return []
    return list(dict.fromkeys(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)))


class BertPhraseEmbedder:
    """Mean-pooled, L2-normalized BERT phrase embedder with in-memory caching."""

    def __init__(self, model_name: str = "bert-base-uncased", device: Optional[torch.device] = None):
        from transformers import AutoModel, AutoTokenizer

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.cache: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def __call__(self, phrases: Sequence[str], batch_size: int = 256) -> torch.Tensor:
        missing = [p for p in dict.fromkeys(phrases) if p not in self.cache]
        for start in range(0, len(missing), batch_size):
            chunk = missing[start : start + batch_size]
            enc = self.tokenizer(
                chunk, padding=True, truncation=True, max_length=32, return_tensors="pt"
            ).to(self.device)
            hidden = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            normed = F.normalize(pooled, dim=1)
            for phrase, vec in zip(chunk, normed):
                self.cache[phrase] = vec
        return torch.stack([self.cache[p] for p in phrases])


def compute_bert_bleu4(
    candidates: Sequence[str],
    references_list: Sequence[Sequence[str]],
    embed_fn: Callable[[Sequence[str]], torch.Tensor],
    alpha: float = 0.5,
    eps: float = 1e-8,
    return_details: bool = False,
) -> float | Dict[str, float]:
    """Compute BERT-BLEU4 with optional P1-P4 and LP breakdown.

    Args:
        candidates: Generated captions.
        references_list: Reference caption lists aligned with ``candidates``.
        embed_fn: Callable mapping a sequence of n-gram strings to an L2-normalized [N, D] tensor.
        alpha: Length-penalty decay coefficient.
        eps: Numerical floor for log precision.
        return_details: If True, return dict with ``bert_bleu4``, ``p1``..``p4``, and ``lp``.
    """
    if len(candidates) != len(references_list):
        raise ValueError("candidates and references_list must have the same length")
    if not candidates:
        empty = {"bert_bleu4": 0.0, "p1": 0.0, "p2": 0.0, "p3": 0.0, "p4": 0.0, "lp": 0.0}
        return empty if return_details else 0.0

    scores: List[float] = []
    lps: List[float] = []
    p_lists: List[List[float]] = [[], [], [], []]

    for cand, refs in zip(candidates, references_list):
        ct = tokenize_text(cand)
        rts = [tokenize_text(r) for r in refs if str(r).strip()]
        if not ct or not rts:
            scores.append(0.0)
            lps.append(0.0)
            for n_idx in range(4):
                p_lists[n_idx].append(0.0)
            continue

        ref_len = sum(len(r) for r in rts) / len(rts)
        lp = math.exp(-alpha * abs(len(ct) - ref_len) / max(ref_len, 1.0))

        precisions: List[float] = []
        for n in range(1, 5):
            c_grams = unique_ngrams(ct, n)
            r_grams = list(dict.fromkeys(g for rt in rts for g in unique_ngrams(rt, n)))
            if not c_grams or not r_grams:
                precisions.append(eps)
                p_lists[n - 1].append(0.0)
                continue
            r_emb = F.normalize(embed_fn(r_grams).float(), dim=1)
            c_emb = F.normalize(embed_fn(c_grams).float(), dim=1)
            sim = r_emb @ c_emb.T
            p_n = float(sim.max(dim=1).values.clamp(min=0.0, max=1.0).mean().item())
            precisions.append(max(p_n, eps))
            p_lists[n - 1].append(p_n)

        score = lp * math.exp(sum(math.log(p) for p in precisions) / 4.0)
        scores.append(min(max(score, 0.0), 1.0))
        lps.append(lp)

    mean_score = float(np.mean(scores))
    if not return_details:
        return mean_score
    return {
        "bert_bleu4": mean_score,
        "p1": float(np.mean(p_lists[0])),
        "p2": float(np.mean(p_lists[1])),
        "p3": float(np.mean(p_lists[2])),
        "p4": float(np.mean(p_lists[3])),
        "lp": float(np.mean(lps)),
    }


def compute_object_mention_recall(
    candidates: Sequence[str],
    object_lists: Sequence[Iterable[str]],
) -> Dict[str, float]:
    """Macro and micro object-mention recall (grounding-sensitive proxy, not bbox grounding)."""
    if len(candidates) != len(object_lists):
        raise ValueError("candidates and object_lists must have the same length")

    per_image: List[float] = []
    hits_total = 0
    objs_total = 0

    for cand, objs in zip(candidates, object_lists):
        unique_objs = [o.strip().lower() for o in dict.fromkeys(objs) if str(o).strip()]
        if not unique_objs:
            continue
        low = str(cand).lower()
        hits = 0
        for obj in unique_objs:
            pattern = re.compile(rf"\b{re.escape(obj)}s?\b")
            if pattern.search(low):
                hits += 1
        per_image.append(hits / len(unique_objs))
        hits_total += hits
        objs_total += len(unique_objs)

    return {
        "macro_recall": float(np.mean(per_image)) if per_image else 0.0,
        "micro_recall": (hits_total / objs_total) if objs_total else 0.0,
        "images_evaluated": len(per_image),
        "objects_evaluated": objs_total,
    }
