# Added EfficientNetV2-S Options

The training script supports three retrieval-focused options:

- `--pooling gem`: use GeM pooling instead of average pooling.
- `--use-projection --embedding-dim 512`: add a projection head before L2 normalization.
- `--select-best-triplet`: hold out disjoint GLDv2 landmark labels, evaluate triplet accuracy after every epoch, save the best checkpoint to `--output`, and save the final epoch to `*_last.pt`.

Recommended Colab training command:

```python
!python scripts/train.py \
  --csv /content/gldv2/train_10gb_labels.csv \
  --image-root /content/gldv2 \
  --pretrained \
  --pooling gem \
  --use-projection \
  --embedding-dim 512 \
  --select-best-triplet \
  --val-fraction 0.1 \
  --max-val-triplets 1000 \
  --epochs 5 \
  --batch-size 16 \
  --labels-per-batch 8 \
  --images-per-label 2 \
  --lr 3e-4 \
  --backbone-lr 3e-5 \
  --triplet-weight 0.2 \
  --triplet-margin 0.2 \
  --output /content/drive/MyDrive/gldv2_project/checkpoints/efficientnetv2_s_gem_best.pt
```

Inference with the selected best checkpoint:

```python
!python scripts/predict_triplets.py \
  --checkpoint /content/drive/MyDrive/gldv2_project/checkpoints/efficientnetv2_s_gem_best.pt \
  --triplets /content/data/triplets.json \
  --image-root /content/data/validation \
  --tta flip \
  --output /content/drive/MyDrive/gldv2_project/outputs/efficientnetv2_s_gem_scores.csv
```

## Windows RTX 4090 Terminal

Run the local terminal app:

```bat
run_windows.bat
```

or:

```powershell
python windows_app.py
```

Recommended local order:

1. `Install requirements`
2. `Check NVIDIA GPU`
3. `Set dataset root`
4. `Train baseline GeM/projection`
5. `Mine hard negatives`
6. `Hard-negative fine-tune`
7. `Predict triplets`
8. `Evaluate score CSV`

The hard-negative fine-tune menu asks for `GLDV2` confirmation because it is only valid when `outputs\hard_negatives.csv` was mined from GLDv2 training images. Do not use scoring or validation images for mining or fine-tuning.

Equivalent hard-negative commands:

```powershell
python scripts\mine_hard_negatives.py `
  --checkpoint checkpoints\efficientnetv2_s_gem_best.pt `
  --csv D:\datasets\triplet\gldv2\train_10gb_labels.csv `
  --image-root D:\datasets\triplet\gldv2 `
  --top-k 20 `
  --batch-size 128 `
  --chunk-size 512 `
  --output outputs\hard_negatives.csv
```

```powershell
python scripts\train.py `
  --csv D:\datasets\triplet\gldv2\train_10gb_labels.csv `
  --image-root D:\datasets\triplet\gldv2 `
  --pooling gem `
  --use-projection `
  --embedding-dim 512 `
  --select-best-triplet `
  --init-checkpoint checkpoints\efficientnetv2_s_gem_best.pt `
  --hard-negatives-csv outputs\hard_negatives.csv `
  --hard-negative-batch-size 64 `
  --hard-negative-ratio 0.7 `
  --hard-negative-weight 0.5 `
  --epochs 5 `
  --batch-size 64 `
  --labels-per-batch 16 `
  --images-per-label 4 `
  --num-workers 8 `
  --lr 5e-5 `
  --backbone-lr 1e-5 `
  --output checkpoints\efficientnetv2_s_hard_best.pt
```
