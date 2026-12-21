# Remote-Sensing Image Captioning on VRSBench

An ongoing empirical study of parameter-efficient vision-language bridges, training-time optimizations, and visual-grounding failure modes for overhead image captioning on VRSBench.

Status: modular `src/` package and CLI scripts (`scripts/train.py`, `scripts/eval.py`, `scripts/infer.py`) are implemented and verified by CPU unit tests (`pytest tests/`). The current baseline pairs frozen RemoteCLIP ViT-B/32 with frozen GPT-2 and trainable cross-attention (29.253M trainable parameters out of 241.54M total), reaching 0.7268 BERT-BLEU4 on the 512-image development subset and 0.7191 (95% CI: [0.7173, 0.7209]) on the full 9,350-image validation split. Controlled follow-up ablations remain queued.

## Three experimental findings so far

1. Bridge capacity drove larger gains than encoder choice under our compute budget. A 0.591M-parameter prefix MLP collapsed into repeated template on both OpenAI CLIP ViT-B/16 (0.6654) and RemoteCLIP ViT-B/32 (0.6413). Switching to trainable GPT-2 cross-attention layers raised development BERT-BLEU4 to 0.7185 (CLIP) and 0.7268 (RemoteCLIP). Because the two bridges differ by 49.5x in trainable parameters, this comparison measures deployed capacity rather than a parameter-matched ablation.
2. Template openers inflate text-overlap metrics. Under our template filter, recurring source and resolution phrases (such as "This high-resolution image from GoogleEarth...") make up roughly 35% of training caption words and 37% of validation caption words. Predictable openers lower teacher-forced cross-entropy loss and raise semantic n-gram overlap without requiring visual grounding.
3. BERT-BLEU4 is weakly sensitive to visual corruption. In a 512-image stress test on the fixed RemoteCLIP + GPT-2 checkpoint, shuffling images reduced BERT-BLEU4 by 0.0241 (0.7309 to 0.7068), whereas object-mention recall fell by 31.40 percentage points (46.99% to 15.59%). Pairing semantic overlap with a grounding-sensitive diagnostic exposes visual blindness that aggregate caption scores hide.

## Architecture comparison on VRSBench

The table below summarizes the six verified model families evaluated on the fixed 512-image development subset (seed 42, single run on two Kaggle T4 GPUs).

| Model | Bridge | Total params | Trainable params | Dev BB4 | Peak epoch | Throughput | Notebook |
|---|---|---:|---:|---:|---:|---:|---|
| ResNet-50 + LSTM | Frozen, pooled | 30.7M | 7.17M | 0.6644 | 4 | 1,602 img/s | [`02_cnn_lstm_ablations.ipynb`](notebooks/02_cnn_lstm_ablations.ipynb) |
| ViT-B/16 + GPT-2 | Cross-attn (384 px) | 239.2M | 28.96M | 0.7198* | n/a | n/a | [`04_vit_gpt2_baseline.ipynb`](notebooks/04_vit_gpt2_baseline.ipynb) |
| CLIP ViT-B/16 + GPT-2 | Prefix MLP | 210.8M | 0.591M | 0.6654 | 7 | 24 img/s | [`05a_clip_gpt2_prefix.ipynb`](notebooks/05a_clip_gpt2_prefix.ipynb) |
| CLIP ViT-B/16 + GPT-2 | Cross-attn | 239.8M | 29.55M | 0.7185 | 9 | 51 img/s | [`05b_clip_gpt2_crossattn.ipynb`](notebooks/05b_clip_gpt2_crossattn.ipynb) |
| RemoteCLIP ViT-B/32 + GPT-2 | Prefix MLP | 212.9M | 0.591M | 0.6413 | 9 | 53 img/s | [`06a_remoteclip_gpt2_prefix.ipynb`](notebooks/06a_remoteclip_gpt2_prefix.ipynb) |
| RemoteCLIP ViT-B/32 + GPT-2 | Cross-attn | 241.54M | 29.253M | 0.7268 | 5 | 55 img/s | [`06b_remoteclip_gpt2_crossattn_dev.ipynb`](notebooks/06b_remoteclip_gpt2_crossattn_dev.ipynb) |

*`04_vit_gpt2_baseline.ipynb` oscillated between 0.692 and 0.7198 across epochs (LP = 0.853).

Full-split validation on the selected RemoteCLIP ViT-B/32 + GPT-2 cross-attention configuration scored 0.7191 (95% CI: [0.7173, 0.7209]) across all 9,350 validation images ([`06c_remoteclip_gpt2_fullval.ipynb`](notebooks/06c_remoteclip_gpt2_fullval.ipynb)).

## Visual-grounding stress test

The grounding_test diagnostic evaluates the fixed RemoteCLIP + GPT-2 cross-attention checkpoint without retraining across five input perturbations (512 images for BERT-BLEU4; 510 images and 605 annotated objects for object-mention recall). Raw CSVs live in `results/metrics/` and the notebook is [`07_grounding_test.ipynb`](notebooks/07_grounding_test.ipynb).

| Visual input condition | BERT-BLEU4 | Object-mention recall | Mean length (words) |
|---|---:|---:|---:|
| Normal | 0.7309 | 46.99% | 49.55 |
| Shuffled image | 0.7068 (-0.0241) | 15.59% (-31.40 pp) | 49.55 |
| Blank image | 0.6472 | 0.00% | 30.00 |
| Constant caption | 0.6578 | 22.81% | 30.00 |
| Random caption | 0.6621 | 6.08% | 56.19 |

Object-mention recall checks whether annotated class names appear in the generated caption. It does not measure object counts, attributes, or spatial relations (`left`, `right`, `top`, `bottom`), which remain frequent error modes. A post-hoc decoding sweep (`results/metrics/grounding_test_decoding_sweep.csv`) reached 0.7386 on the 512-image subset with greedy decoding and `no_repeat_ngram_size=3`, which has not yet been verified on the full 9,350-image split.

## Current RemoteCLIP + GPT-2 pipeline

```text
512x512 RGB patch -> uint8 384x384 memmap cache -> bicubic 224x224 + CLIP norm
  -> frozen RemoteCLIP ViT-B/32 (49 spatial patch tokens x 768)
  -> trainable MLP projector (768 -> 576 -> GELU -> 768)
  -> frozen GPT-2 + trainable cross-attention and LayerNorm in 12 blocks (29,252,928 trainable params)
  -> beam search (width 4, max_len 72) -> BERT-BLEU4
```

Training uses FP16 AMP with `GradScaler`, micro-batch size 32 with 2-step gradient accumulation (effective batch 64), AdamW (`lr=5e-5`, `weight_decay=1e-2`, zero decay on biases and LayerNorm), 300-step linear warmup with cosine decay to `0.05x`, gradient clipping at norm 1.0, label smoothing 0.1, and length-bucketed batching. Geometric augmentations are disabled because flips and rotations invalidate directional phrases in VRSBench captions.

## Repository layout

```text
vrsbench-captioning/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── configs/                       # YAML experiment configs (`remoteclip_gpt2.yaml`)
├── src/                           # Modular config, data, model, metrics, train, eval, infer
├── scripts/                       # CLI entry points for train, eval, and infer
├── tests/                         # CPU unit tests for model, metrics, data, and configs
├── notebooks/                     # 11 canonical executed/clean experiment notebooks
├── results/
│   ├── figures/                   # Dataset audit plots (F01-F08) and sample galleries
│   └── metrics/                   # grounding_test, speed, and decoding sweep CSVs
└── docs/
    └── experiments.md             # Detailed ablations, failure analysis, and methodological confounds
```

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train with per-epoch validation and best-checkpoint saving:

```bash
python scripts/train.py --config configs/remoteclip_gpt2.yaml
```

Evaluate a saved checkpoint (add `--grounding-test` for normal/shuffled/blank stress tests, or `--eval-samples 0` for all 9,350 validation images):

```bash
python scripts/eval.py --config configs/remoteclip_gpt2.yaml --checkpoint outputs/best_checkpoint.pt --grounding-test
```

Caption one image or a directory of images:

```bash
python scripts/infer.py --checkpoint outputs/best_checkpoint.pt --image path/to/image.png
```

Run offline CPU unit tests:

```bash
pytest tests/
```

The CLI downloads `xiang709/VRSBench`, `chendelong/RemoteCLIP` (`RemoteCLIP-ViT-B-32.pt`), `gpt2`, and `bert-base-uncased` from Hugging Face on first run. Override paths via `configs/remoteclip_gpt2.yaml`, CLI flags (`--data-dir`, `--cache-dir`, `--output-dir`), or environment variables (`VRSBENCH_DATA_DIR`, `VRSBENCH_CACHE_DIR`). Expect at least 15 GB of CUDA VRAM for training. The original standalone notebook remains at [`notebooks/06d_remoteclip_gpt2_clean_pipeline.ipynb`](notebooks/06d_remoteclip_gpt2_clean_pipeline.ipynb).

Trained checkpoints (~920 MB) are excluded from Git via `.gitignore` and will be published to Hugging Face Hub once the refactored training loop is verified.

## Known confounds and active roadmap

Every limitation below is tracked as an active engineering or experimental work item rather than left unaddressed:

- **Controlled ablations:** Run a matched OpenAI CLIP ViT-B/32 baseline via `--backbone openai_clip_vit_b32` (removing the 196-token vs. 49-token patch-size confound against ViT-B/16) and a parameter-matched prefix mapper against cross-attention.
- **Template-aware training:** Run `--template-weight` sweeps for opener-downweighted and content-only loss masking, and report both full-caption and opener-stripped metrics.
- **Broader evaluation:** Add CIDEr, SPICE, CHAIR, CLIPScore, and spatial-relation checks across at least three random seeds, plus out-of-distribution evaluation on RSICD or RSITMD (accounting for RemoteCLIP's DOTA/DIOR pretraining overlap).
- **Exposure-bias reduction:** Evaluate scheduled sampling or SCST to address the observed P1-to-P4 precision drop and epoch-5 validation divergence.

See [`docs/experiments.md`](docs/experiments.md) for full CNN-LSTM and preprocessing tables, qualitative hallucination examples, and experimental notes.

## References

- Zheng et al. (2024), *VRSBench: A Comprehensive Vision-Language Benchmark for Remote Sensing* (arXiv:2403.20187)
- Liu et al. (2024), *RemoteCLIP: A Vision Language Foundation Model for Remote Sensing* (arXiv:2306.11029)
- Mokady, Hertz, and Bermano (2021), *ClipCap: CLIP Prefix for Image Captioning* (arXiv:2111.09734)
- Radford et al. (2021), *CLIP*; Radford et al. (2019), *GPT-2*; Zhang et al. (2020), *BERTScore*

## License

MIT. See [`LICENSE`](LICENSE).
