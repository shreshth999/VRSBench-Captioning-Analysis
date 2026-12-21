"""CPU unit tests for Captioner parameter count, eval-mode enforcement, and loss weighting."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel

from src.model import Captioner, build_projector, count_parameters


class DummyVisionEncoder(nn.Module):
    """Lightweight stub emitting [B, 49, 768] patch tokens like ViT-B/32."""

    def __init__(self, n_tokens: int = 49, dim: int = 768):
        super().__init__()
        self.n_tokens = n_tokens
        self.dim = dim
        self.drop = nn.Dropout(0.1)
        self.proj = nn.Linear(3, dim)

    def forward(self, x: torch.Tensor):
        batch = x.size(0)
        mean_rgb = x.mean(dim=(2, 3))
        tokens = self.proj(mean_rgb).unsqueeze(1).expand(batch, self.n_tokens, self.dim)
        return mean_rgb, self.drop(tokens)


def _build_gpt2_cross_attn_offline(vocab_size: int = 50258, bos_id: int = 50256, eos_id: int = 50256, pad_id: int = 50257):
    cfg = GPT2Config(add_cross_attention=True)
    decoder = GPT2LMHeadModel(cfg)
    decoder.resize_token_embeddings(vocab_size)
    decoder.config.bos_token_id = bos_id
    decoder.config.eos_token_id = eos_id
    decoder.config.pad_token_id = pad_id
    for param in decoder.parameters():
        param.requires_grad_(False)
    for block in decoder.transformer.h:
        for param in block.crossattention.parameters():
            param.requires_grad_(True)
        for param in block.ln_cross_attn.parameters():
            param.requires_grad_(True)
    return decoder


def test_trainable_param_count_matches_reference():
    vision = DummyVisionEncoder(n_tokens=49, dim=768)
    for param in vision.parameters():
        param.requires_grad_(False)
    decoder = _build_gpt2_cross_attn_offline()
    projector = build_projector(768, 576, decoder.config.n_embd)
    model = Captioner(
        vision_encoder=vision,
        projector=projector,
        decoder=decoder,
        bos_id=50256,
        eos_id=50256,
        pad_id=50257,
    )
    _, n_train = count_parameters(model)
    assert n_train == 29_252_928


def test_frozen_submodules_stay_in_eval_mode():
    vision = DummyVisionEncoder(n_tokens=16, dim=32)
    for param in vision.parameters():
        param.requires_grad_(False)
    cfg = GPT2Config(
        vocab_size=100,
        n_positions=32,
        n_embd=32,
        n_layer=2,
        n_head=4,
        add_cross_attention=True,
    )
    decoder = GPT2LMHeadModel(cfg)
    for param in decoder.parameters():
        param.requires_grad_(False)
    for block in decoder.transformer.h:
        for param in block.crossattention.parameters():
            param.requires_grad_(True)
        for param in block.ln_cross_attn.parameters():
            param.requires_grad_(True)
    projector = build_projector(32, 24, 32)
    model = Captioner(vision, projector, decoder, bos_id=1, eos_id=2, pad_id=0, encoder_size=32, max_len=16)

    model.train(True)
    assert not model.vision_encoder.training
    assert not model.decoder.transformer.wte.training
    assert not model.decoder.transformer.wpe.training
    assert not model.decoder.transformer.drop.training
    assert not model.decoder.transformer.ln_f.training
    assert not model.decoder.lm_head.training
    assert model.projector.training
    for block in model.decoder.transformer.h:
        assert not block.attn.training
        assert not block.mlp.training
        assert not block.ln_1.training
        assert not block.ln_2.training
        assert block.crossattention.training
        assert block.ln_cross_attn.training


def test_forward_with_token_weights_and_state_dict_roundtrip():
    vision = DummyVisionEncoder(n_tokens=8, dim=32)
    for param in vision.parameters():
        param.requires_grad_(False)
    cfg = GPT2Config(
        vocab_size=64,
        n_positions=16,
        n_embd=32,
        n_layer=1,
        n_head=4,
        add_cross_attention=True,
    )
    decoder = GPT2LMHeadModel(cfg)
    for param in decoder.parameters():
        param.requires_grad_(False)
    for block in decoder.transformer.h:
        for param in block.crossattention.parameters():
            param.requires_grad_(True)
        for param in block.ln_cross_attn.parameters():
            param.requires_grad_(True)
    model = Captioner(
        vision, build_projector(32, 16, 32), decoder, bos_id=1, eos_id=2, pad_id=0, encoder_size=32, max_len=12
    )

    x = torch.randint(0, 256, (2, 32, 32, 3), dtype=torch.uint8)
    caps = torch.tensor([[1, 5, 6, 7, 2, 0], [1, 8, 9, 2, 0, 0]], dtype=torch.long)
    weights = torch.tensor(
        [[1.0, 0.2, 0.2, 1.0, 1.0, 0.0], [1.0, 0.5, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32
    )

    loss_uniform = model(x, caps)
    loss_weighted = model(x, caps, token_weights=weights)
    assert torch.isfinite(loss_uniform)
    assert torch.isfinite(loss_weighted)
    assert not torch.allclose(loss_uniform, loss_weighted)

    saved = model.trainable_state_dict()
    assert all("vision_encoder" not in k for k in saved)
    model.load_trainable_state_dict({"trainable_state_dict": saved})
