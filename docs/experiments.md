# Experimental Record and Failure Analysis

This document records the verified experiments, ablations, diagnostic metrics, and known methodological confounds in this repository. All training runs executed on Kaggle notebooks with two NVIDIA T4 GPUs under a fixed random seed (`SEED = 42`).

## Dataset audit and metric definition

VRSBench contains 29,614 overhead RGB patches (512x512 px) derived from DOTA-v2 (20,310 patches) and DIOR (9,304 patches), split into 20,264 training images and 9,350 validation images. Two duplicate or missing IDs leave 20,262 unique images in the training cache. Captions average 52 words across three to seven sentences, with a 9,588-word vocabulary.

Under the broader template rule in [`01_eda_and_template.ipynb`](../notebooks/01_eda_and_template.ipynb), recurring source and resolution openers ("This high-resolution image from GoogleEarth...", "The image, sourced from GoogleEarth,...") account for roughly 35% of training caption words and 37% of validation caption words.

Main comparisons use BERT-BLEU4 with mean-pooled, L2-normalized `bert-base-uncased` n-gram embeddings $E(\cdot)$:

- $P_n = \frac{1}{|R_n|} \sum_{r \in R_n} \max_{c \in C_n} \cos(E(c), E(r))$ for $n \in \{1, 2, 3, 4\}$
- $\text{BERT-BLEU4} = \text{LP} \cdot \exp\left(\frac{1}{4}\sum_{n=1}^{4} \log P_n\right)$, where $\text{LP} = \exp\left(-0.5 \cdot \frac{|L_C - L_R|}{L_R}\right)$

## CNN-LSTM screening and preprocessing ablations

Five 4-epoch CNN-LSTM runs on the 512-image development subset ([`02_cnn_lstm_ablations.ipynb`](../notebooks/02_cnn_lstm_ablations.ipynb)):

| Experiment | Total params (M) | Trainable params (M) | 4-epoch dev BB4 | Throughput |
|---|---:|---:|---:|---:|
| ResNet-50, frozen, pooled | 30.7 | 7.17 | 0.6644 | 1,602 img/s |
| ResNet-50, trainable, pooled | 30.7 | 30.68 | 0.6345 | 266 img/s |
| ResNet-50, trainable, grid attn | 36.6 | 36.58 | 0.6621 | 106 img/s |
| MobileNetV3, trainable, pooled | 9.0 | 9.03 | 0.6432 | 390 img/s |
| MobileNetV3, trainable, grid attn | 11.9 | 11.87 | 0.6477 | 190 img/s |

Extending frozen pooled ResNet-50 from epoch 4 to epoch 10 lowered validation cross-entropy loss from 3.24 to 2.7486 and raised validation token accuracy from 0.37 to 0.434, while BERT-BLEU4 dropped to 0.6450. This loss-metric divergence recurred in later transformer runs.

Six 4-epoch preprocessing settings on frozen ResNet-50 ([`03_preprocessing_sweep.ipynb`](../notebooks/03_preprocessing_sweep.ipynb)):

| Setting | Dev BB4 | Throughput | Decision |
|---|---:|---:|---|
| `P0_baseline_224` | 0.6644 | 928 img/s | Baseline |
| `P1_resize_320` | 0.6645 | 898 img/s | Negligible gain |
| `P2_resize_384` | 0.6647 | 762 img/s | Used for cached uint8 store |
| `P3_clahe_224` | 0.6643 | 762 img/s | Dropped (no gain) |
| `P4_rs_orientation_224` | 0.6644 | 138 img/s | Dropped (breaks directional text) |
| `P5_photometric_224` | 0.6644 | 133 img/s | Dropped (slow, no gain) |

## Transformer bridge progression (ViT, CLIP, RemoteCLIP)

- **ImageNet-21k ViT-B/16 + GPT-2 cross-attention** ([`04_vit_gpt2_baseline.ipynb`](../notebooks/04_vit_gpt2_baseline.ipynb)): 239.2M total, 28.96M trainable. Uses 576 spatial patch tokens at 384x384 px. Development BERT-BLEU4 oscillated between 0.692 and 0.7198 (P1 ~0.92, P2 ~0.84, P3 ~0.80, P4 ~0.78, LP = 0.853).
- **OpenAI CLIP ViT-B/16 + GPT-2 prefix MLP** ([`05a_clip_gpt2_prefix.ipynb`](../notebooks/05a_clip_gpt2_prefix.ipynb)): 210.8M total, 0.591M trainable (768 -> 384 -> 768). Peaked at 0.6654 at epoch 7 (P1 = 0.9044, P4 = 0.7470, LP = 0.8275, val loss 3.9467, 24 img/s). Logged captions show template repetition.
- **OpenAI CLIP ViT-B/16 + GPT-2 cross-attention** ([`05b_clip_gpt2_crossattn.ipynb`](../notebooks/05b_clip_gpt2_crossattn.ipynb)): 239.8M total, 29.55M trainable. Peaked at 0.7185 at epoch 9 (P1 = 0.9281, P2 = 0.8435, P3 = 0.7990, P4 = 0.7840, LP = 0.8588, val loss 3.0784, 0% empty captions, mean length 48.1, 51 img/s).
- **RemoteCLIP ViT-B/32 + GPT-2 prefix MLP** ([`06a_remoteclip_gpt2_prefix.ipynb`](../notebooks/06a_remoteclip_gpt2_prefix.ipynb)): 212.9M total, 0.591M trainable. Peaked at 0.6413 at epoch 9 (P1 = 0.895, P4 = 0.718, val loss 4.0211, 53 img/s). Collapsed into loops such as `"This is an image of an image..."` on tennis courts and `"This image, taken by NASA, shows an image of an asteroid"` on a bridge patch.
- **RemoteCLIP ViT-B/32 + GPT-2 cross-attention** ([`06b_remoteclip_gpt2_crossattn_dev.ipynb`](../notebooks/06b_remoteclip_gpt2_crossattn_dev.ipynb)): 241.543M total, 29.253M trainable (0.886M projector + 28.367M cross-attention). Peaked at 0.7268 at epoch 5 (P1 = 0.9311, P2 = 0.8508, P3 = 0.8075, P4 = 0.7928, LP = 0.8620, 0% empty captions, mean length 51.4, 55 img/s), then plateaued near 0.72 while validation loss kept falling.
- **Full 9,350-image validation run** ([`06c_remoteclip_gpt2_fullval.ipynb`](../notebooks/06c_remoteclip_gpt2_fullval.ipynb)): 5-epoch training of the 29.253M cross-attention model scored 0.719078 (95% CI: [0.717292, 0.720875]) on all 9,350 validation images.

## grounding_test diversity, speed, and decoding diagnostics

From [`07_grounding_test.ipynb`](../notebooks/07_grounding_test.ipynb) and `results/metrics/`:

- **Corpus diversity (`distinct-1..4`):** Normal and shuffled inputs both produced 0.0119 / 0.0498 / 0.1030 / 0.1621, compared to 0.0438 / 0.2530 / 0.5050 / 0.6898 for random reference captions. Low n-gram diversity confirms heavy template reuse.
- **Greedy inference speed (`grounding_test_speed_benchmark.csv`, `beam=1`):** Cached FP32 reached 16.95 img/s (58.99 ms/img), uncached FP32 16.43 img/s, cached AMP 12.31 img/s, uncached AMP 12.17 img/s.
- **Decoding sweep (`grounding_test_decoding_sweep.csv`, 27 configs on 512 images):** Best observed BERT-BLEU4 was 0.7386 (`beam=1, no_repeat_ngram_size=3, repetition_penalty=1.0`, mean length 55.5). `beam=8, nr=3, lp=1.0, rep_pen=1.2` scored 0.7351; `beam=4, nr=3, lp=1.2, rep_pen=1.1` scored 0.7345. None of these post-hoc settings have been verified on the full 9,350-image split yet.

## Recurring failure modes

1. **Template collapse in low-capacity bridges:** The 0.591M prefix MLPs loop on high-frequency opener tokens instead of conditioning on patch content.
2. **Class hallucination:** Severe hallucinations ("asteroid" for a bridge) drop under cross-attention, though secondary objects remain error-prone.
3. **Spatial and attribute drift:** Cross-attention recovers primary objects (tennis courts, bridges, stations) but invents unsupported `left`/`right`/`top`/`bottom` relations and omits secondary attributes (surface color, fences, tracks).
4. **Exposure bias and P1-to-P4 drop:** Unigram semantic precision reaches 0.90 to 0.93 while 4-gram precision falls to 0.72 to 0.79. Teacher forcing exposes the decoder only to reference prefixes during training, and label smoothing (0.1) does not resolve train-test rollout mismatch.

## Methodological confounds to resolve next

- **Patch-size confound:** OpenAI CLIP used ViT-B/16 (196 tokens at 224 px) while RemoteCLIP used ViT-B/32 (49 tokens at 224 px). The +0.0083 gap (0.7268 vs. 0.7185) mixes domain pretraining with spatial token granularity.
- **Parameter-budget confound:** Prefix (0.591M) vs. cross-attention (29.253M) differs by 49.5x in trainable parameters; an equal-budget prefix mapper is needed for a controlled bridge comparison.
- **Pretraining overlap:** RemoteCLIP's pretraining corpus includes DOTA and DIOR imagery (without VRSBench captions). Frozen visual features may have seen validation imagery during pretraining, making OOD testing on RSICD or RSITMD necessary.
- **Single-seed and metric coverage:** All runs use `SEED = 42` without multi-seed variance estimates, and standard captioning metrics (BLEU-1..4, METEOR, ROUGE-L, CIDEr, SPICE, CLIPScore, CHAIR) are not yet computed.
