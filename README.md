# EfficientNetV2-S Landmark Fine-tuning

`timm`의 `tf_efficientnetv2_s.in21k` 사전학습 백본을 GLDv2 이미지로
파인튜닝하고, triplet `(A1, A2, B1)`의 두 cosine similarity를 CSV로
출력하는 독립 프로젝트입니다.

## 고정 모델 설정

- 백본: `tf_efficientnetv2_s.in21k`
- 입력: 300 x 300, bicubic
- 정규화: mean `(0.5, 0.5, 0.5)`, std `(0.5, 0.5, 0.5)`
- 배치: 8개 라벨 x 라벨당 2장 = 16장
- 손실: cross entropy + `0.2 * batch-hard triplet loss`
- 임베딩: EfficientNetV2-S의 1280차원 pooled feature를 L2 정규화

분류 logits는 정규화 전 feature에서 계산합니다. 정규화된 feature를
분류기에 넣어 CE loss가 정체되는 문제를 피하기 위한 구성입니다.

## Colab

프로젝트가 Drive의 `MyDrive/gldv2_project/ft`에 있다고 가정합니다.

### 1. 준비

```python
from google.colab import drive
drive.mount("/content/drive")

%cd /content/drive/MyDrive/gldv2_project/ft
!pip install -q -r requirements.txt
```

### 2. 학습

한국 랜드마크를 제거한 GLDv2 학습 CSV와 이미지만 사용합니다.

```python
!python scripts/train.py \
  --csv /content/gldv2/train_10gb_labels.csv \
  --image-root /content/gldv2 \
  --pretrained \
  --epochs 3 \
  --output /content/drive/MyDrive/gldv2_project/checkpoints/efficientnetv2_s_ft.pt
```

T4에서 메모리가 부족하면 배치 구성을 함께 줄입니다.

```python
!python scripts/train.py \
  --csv /content/gldv2/train_10gb_labels.csv \
  --image-root /content/gldv2 \
  --pretrained \
  --epochs 3 \
  --batch-size 8 \
  --labels-per-batch 4 \
  --images-per-label 2 \
  --output /content/drive/MyDrive/gldv2_project/checkpoints/efficientnetv2_s_ft.pt
```

각 에폭은 `efficientnetv2_s_ft_epoch01.pt`처럼 별도로 보존되고, 지정한
출력 파일에는 마지막 에폭이 저장됩니다.

### 3. 추론

```python
!python scripts/predict_triplets.py \
  --checkpoint /content/drive/MyDrive/gldv2_project/checkpoints/efficientnetv2_s_ft_epoch01.pt \
  --triplets /content/data/triplets.json \
  --image-root /content/data/validation \
  --tta flip \
  --output /content/drive/MyDrive/gldv2_project/outputs/efficientnetv2_s_scores.csv
```

출력 CSV에는 원본 triplet 열과 다음 두 열이 추가됩니다.

- `sim_anchor_positive`
- `sim_anchor_negative`

### 4. 정확도 확인

```python
!python scripts/evaluate_scores.py \
  --scores /content/drive/MyDrive/gldv2_project/outputs/efficientnetv2_s_scores.csv
```

## 이전 체크포인트에서 계속 학습

같은 프로젝트가 생성한 체크포인트만 사용합니다.

```python
!python scripts/train.py \
  --csv /content/gldv2/train_10gb_labels.csv \
  --image-root /content/gldv2 \
  --init-checkpoint /content/drive/MyDrive/gldv2_project/checkpoints/efficientnetv2_s_ft_epoch01.pt \
  --epochs 1 \
  --output /content/drive/MyDrive/gldv2_project/checkpoints/efficientnetv2_s_continued.pt
```

`--init-checkpoint`를 사용하면 `--pretrained`는 생략합니다. optimizer 상태를
재개하는 방식이 아니라 저장된 모델 weight에서 새 파인튜닝을 시작합니다.
