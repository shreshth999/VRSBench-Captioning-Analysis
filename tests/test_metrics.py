"""Unit tests for BERT-BLEU4 and object-mention recall."""

from __future__ import annotations

import hashlib
import math

import torch

from src.metrics import compute_bert_bleu4, compute_object_mention_recall


def _hash_embed(phrases, dim: int = 32) -> torch.Tensor:
    """Deterministic unit-norm bag-of-hash embedding for offline unit tests."""
    vecs = []
    for phrase in phrases:
        v = torch.zeros(dim, dtype=torch.float32)
        for tok in phrase.split():
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
            v[h % dim] += 1.0
        if v.norm() == 0:
            v[0] = 1.0
        vecs.append(v / v.norm())
    return torch.stack(vecs)


def test_identical_caption_scores_one():
    text = "The image shows two baseball fields near a straight road."
    details = compute_bert_bleu4([text], [[text]], embed_fn=_hash_embed, return_details=True)
    assert math.isclose(details["bert_bleu4"], 1.0, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(details["lp"], 1.0, rel_tol=1e-6)
    for k in ("p1", "p2", "p3", "p4"):
        assert math.isclose(details[k], 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_empty_captions_return_zero():
    refs = [["A bridge crosses over water beside trees."]]
    assert compute_bert_bleu4([""], refs, embed_fn=_hash_embed) == 0.0
    assert compute_bert_bleu4(["Some text here."], [[""]], embed_fn=_hash_embed) == 0.0
    assert compute_bert_bleu4([], [], embed_fn=_hash_embed) == 0.0


def test_bounds_and_length_penalty():
    ref = "The satellite image depicts a wide bridge spanning a river with green trees along both banks."
    short_cand = "A bridge over a river."
    full_score = compute_bert_bleu4([ref], [[ref]], embed_fn=_hash_embed)
    short_details = compute_bert_bleu4([short_cand], [[ref]], embed_fn=_hash_embed, return_details=True)
    assert 0.0 <= short_details["bert_bleu4"] <= 1.0
    assert short_details["lp"] < 1.0
    assert short_details["bert_bleu4"] < full_score


def test_object_mention_recall_handles_plurals_and_empty():
    cands = [
        "Two tennis courts are adjacent to a bridge.",
        "An empty grassy field with no visible buildings.",
    ]
    objs = [
        ["tennis court", "bridge", "vehicle"],
        [],
    ]
    res = compute_object_mention_recall(cands, objs)
    assert res["images_evaluated"] == 1
    assert res["objects_evaluated"] == 3
    assert math.isclose(res["macro_recall"], 2.0 / 3.0, rel_tol=1e-6)
    assert math.isclose(res["micro_recall"], 2.0 / 3.0, rel_tol=1e-6)
