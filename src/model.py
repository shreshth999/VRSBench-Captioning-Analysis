"""RemoteCLIP/CLIP + MLP projector + GPT-2 cross-attention Captioner."""

from __future__ import annotations

from typing import Dict, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

SUPPORTED_BACKBONES = {
    "remoteclip_vit_b32": ("ViT-B-32", 768),
    "openai_clip_vit_b32": ("ViT-B-32", 768),
    "openai_clip_vit_b16": ("ViT-B-16", 768),
}


def build_vision_encoder(
    backbone: str,
    remoteclip_repo_id: str = "chendelong/RemoteCLIP",
    remoteclip_filename: str = "RemoteCLIP-ViT-B-32.pt",
) -> Tuple[nn.Module, int]:
    """Instantiate a frozen OpenCLIP / RemoteCLIP vision encoder returning spatial patch tokens."""
    import open_clip

    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone '{backbone}'. Choose from: {sorted(SUPPORTED_BACKBONES)}"
        )
    arch, visual_dim = SUPPORTED_BACKBONES[backbone]

    if backbone == "remoteclip_vit_b32":
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(remoteclip_repo_id, remoteclip_filename)
        clip_model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=None)
        clip_model.load_state_dict(
            torch.load(ckpt_path, map_location="cpu", weights_only=False), strict=True
        )
    else:
        clip_model, _, _ = open_clip.create_model_and_transforms(arch, pretrained="openai")

    vision_encoder = clip_model.visual
    vision_encoder.output_tokens = True
    for param in vision_encoder.parameters():
        param.requires_grad_(False)
    vision_encoder.eval()
    return vision_encoder, visual_dim


def build_gpt2_decoder(
    decoder_name: str,
    vocab_size: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
) -> nn.Module:
    """Load GPT-2 with cross-attention layers, freezing base weights and unfreezing cross-attn."""
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config.from_pretrained(decoder_name, add_cross_attention=True)
    decoder = GPT2LMHeadModel.from_pretrained(decoder_name, config=config)
    decoder.resize_token_embeddings(vocab_size)
    with torch.no_grad():
        decoder.get_input_embeddings().weight[pad_id].copy_(
            decoder.get_input_embeddings().weight[eos_id]
        )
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


def build_projector(visual_dim: int, proj_hidden: int, embed_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(visual_dim, proj_hidden),
        nn.GELU(),
        nn.Linear(proj_hidden, embed_dim),
    )


class Captioner(nn.Module):
    """Vision encoder (frozen) -> MLP projector -> GPT-2 with trainable cross-attention."""

    def __init__(
        self,
        vision_encoder: nn.Module,
        projector: nn.Module,
        decoder: nn.Module,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        encoder_size: int = 224,
        label_smoothing: float = 0.1,
        max_len: int = 72,
    ):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.projector = projector
        self.decoder = decoder
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.encoder_size = encoder_size
        self.label_smoothing = label_smoothing
        self.max_len = max_len

        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        """Keep frozen vision encoder and frozen GPT-2 submodules in .eval() mode always."""
        super().train(mode)
        self.vision_encoder.eval()
        self.decoder.eval()
        self.projector.train(mode)
        if hasattr(self.decoder, "transformer") and hasattr(self.decoder.transformer, "h"):
            for block in self.decoder.transformer.h:
                if hasattr(block, "crossattention"):
                    block.crossattention.train(mode)
                if hasattr(block, "ln_cross_attn"):
                    block.ln_cross_attn.train(mode)
        return self

    def visual_tokens(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-2:] != (self.encoder_size, self.encoder_size):
            x = F.interpolate(
                x, size=(self.encoder_size, self.encoder_size), mode="bicubic", align_corners=False
            )
        x = (x - self.mean) / self.std
        with torch.no_grad():
            out = self.vision_encoder(x)
            tokens = out[1] if isinstance(out, tuple) else out
        return self.projector(tokens)

    def forward(
        self,
        x: torch.Tensor,
        captions: torch.Tensor,
        token_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        visual = self.visual_tokens(x)
        inputs = captions[:, :-1]
        targets = captions[:, 1:]
        logits = self.decoder(
            input_ids=inputs,
            attention_mask=(inputs != self.pad_id).long(),
            encoder_hidden_states=visual,
            use_cache=False,
        ).logits

        if token_weights is None:
            return F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=self.pad_id,
                label_smoothing=self.label_smoothing,
            )

        target_weights = token_weights[:, 1:].reshape(-1).float()
        per_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            targets.reshape(-1),
            ignore_index=self.pad_id,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        valid = (targets.reshape(-1) != self.pad_id).float() * target_weights
        return (per_tok * valid).sum() / valid.sum().clamp(min=1.0)

    @torch.no_grad()
    def generate(
        self,
        x: torch.Tensor,
        beam_width: int = 4,
        no_repeat_ngram_size: int = 0,
        repetition_penalty: float = 1.0,
        length_penalty: float = 1.0,
    ) -> torch.Tensor:
        visual = self.visual_tokens(x)
        bos = torch.full((x.size(0), 1), self.bos_id, dtype=torch.long, device=x.device)
        gen_kwargs = {
            "input_ids": bos,
            "attention_mask": torch.ones_like(bos),
            "encoder_hidden_states": visual,
            "max_new_tokens": self.max_len - 1,
            "num_beams": beam_width,
            "do_sample": False,
            "pad_token_id": self.pad_id,
            "bos_token_id": self.bos_id,
            "eos_token_id": self.eos_id,
            "use_cache": True,
        }
        if no_repeat_ngram_size and no_repeat_ngram_size > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
        if repetition_penalty and repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty
        if beam_width > 1 and length_penalty != 1.0:
            gen_kwargs["length_penalty"] = length_penalty
        return self.decoder.generate(**gen_kwargs)

    def trainable_param_names(self) -> Set[str]:
        return {name for name, param in self.named_parameters() if param.requires_grad}

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        names = self.trainable_param_names()
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in names}

    def load_trainable_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        if "trainable_state_dict" in state_dict:
            state_dict = state_dict["trainable_state_dict"]
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        trainable = self.trainable_param_names()
        missing_trainable = sorted(set(missing) & trainable)
        if missing_trainable:
            raise RuntimeError(
                f"Checkpoint is missing trainable parameters: {missing_trainable[:5]} "
                f"({len(missing_trainable)} total)"
            )
        if unexpected:
            raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:5]}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_captioner(
    tokenizer,
    backbone: str = "remoteclip_vit_b32",
    remoteclip_repo_id: str = "chendelong/RemoteCLIP",
    remoteclip_filename: str = "RemoteCLIP-ViT-B-32.pt",
    decoder_name: str = "gpt2",
    proj_hidden: int = 576,
    encoder_size: int = 224,
    label_smoothing: float = 0.1,
    max_len: int = 72,
    assert_trainable_params: Optional[int] = 29_252_928,
) -> Captioner:
    """Construct the full Captioner from Hugging Face / OpenCLIP backbones."""
    vision_encoder, visual_dim = build_vision_encoder(
        backbone=backbone,
        remoteclip_repo_id=remoteclip_repo_id,
        remoteclip_filename=remoteclip_filename,
    )
    decoder = build_gpt2_decoder(
        decoder_name=decoder_name,
        vocab_size=len(tokenizer),
        bos_id=tokenizer.bos_token_id,
        eos_id=tokenizer.eos_token_id,
        pad_id=tokenizer.pad_token_id,
    )
    projector = build_projector(visual_dim, proj_hidden, decoder.config.n_embd)
    model = Captioner(
        vision_encoder=vision_encoder,
        projector=projector,
        decoder=decoder,
        bos_id=tokenizer.bos_token_id,
        eos_id=tokenizer.eos_token_id,
        pad_id=tokenizer.pad_token_id,
        encoder_size=encoder_size,
        label_smoothing=label_smoothing,
        max_len=max_len,
    )
    if assert_trainable_params is not None:
        _, n_train = count_parameters(model)
        assert n_train == assert_trainable_params, (
            f"Expected {assert_trainable_params} trainable params, got {n_train}"
        )
    return model
