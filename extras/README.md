# Supplementary Run Logs

Lightweight JSON training histories and per-epoch sample predictions extracted from the local Kaggle result archives (excluded from Git due to multi-GB checkpoints):

- `run_logs/clip_gpt2_crossattn/history.json`: 10-epoch metrics for CLIP ViT-B/16 + GPT-2 cross-attention (29.55M trainable).
- `run_logs/remoteclip_gpt2_crossattn/history.json`: 10-epoch metrics for RemoteCLIP ViT-B/32 + GPT-2 cross-attention (29.253M trainable).
- `run_logs/remoteclip_gpt2_crossattn/predictions_epoch_01..10.json`: Sample generated captions across epochs 1 to 10.
