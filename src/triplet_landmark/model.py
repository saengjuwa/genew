from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


MODEL_NAME = "tf_efficientnetv2_s.in21k"


class GeMPool2d(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor([p], dtype=torch.float32))
        self.eps = eps

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=self.eps)
        pooled = F.avg_pool2d(
            features.clamp(min=self.eps).pow(p),
            kernel_size=(features.size(-2), features.size(-1)),
        )
        return pooled.pow(1.0 / p).flatten(1)


class EfficientNetV2EmbeddingNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        pretrained: bool,
        embedding_dim: int = 512,
        pooling: str = "avg",
        gem_p: float = 3.0,
        use_projection: bool = False,
    ) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("Install timm with: pip install -r requirements.txt") from exc

        if pooling not in {"avg", "gem"}:
            raise ValueError("pooling must be 'avg' or 'gem'.")

        self.pooling = pooling
        self.use_projection = use_projection
        self.backbone = timm.create_model(
            MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,
            global_pool="" if pooling == "gem" else "avg",
        )
        feature_dim = int(self.backbone.num_features)
        self.pool = GeMPool2d(gem_p) if pooling == "gem" else nn.Identity()
        if use_projection:
            self.embedding_dim = embedding_dim
            self.projection = nn.Sequential(
                nn.Linear(feature_dim, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.SiLU(inplace=True),
            )
        else:
            self.embedding_dim = feature_dim
            self.projection = nn.Identity()
        self.classifier = nn.Linear(self.embedding_dim, num_classes)

    def _to_channels_first(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            return features
        if features.shape[1] == self.backbone.num_features:
            return features
        if features.shape[-1] == self.backbone.num_features:
            return features.permute(0, 3, 1, 2).contiguous()
        return features

    def _extract_features(self, images: torch.Tensor) -> torch.Tensor:
        if self.pooling == "avg":
            return self.backbone(images)

        features = self.backbone.forward_features(images)
        if features.ndim == 4:
            return self.pool(self._to_channels_first(features))
        if features.ndim == 3:
            token_features = features[:, 1:] if features.size(1) > 1 else features
            return token_features.mean(dim=1)
        return features

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self._extract_features(images)
        features = self.projection(features)
        logits = self.classifier(features)
        embeddings = F.normalize(features, p=2, dim=1)
        return embeddings, logits


def create_model(
    num_classes: int,
    pretrained: bool = False,
    embedding_dim: int = 512,
    pooling: str = "avg",
    gem_p: float = 3.0,
    use_projection: bool = False,
) -> nn.Module:
    return EfficientNetV2EmbeddingNet(
        num_classes=num_classes,
        pretrained=pretrained,
        embedding_dim=embedding_dim,
        pooling=pooling,
        gem_p=gem_p,
        use_projection=use_projection,
    )
