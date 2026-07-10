from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from triplet_landmark.data import (
    MODEL_INPUT_SIZE,
    MODEL_MEAN,
    MODEL_STD,
    BalancedBatchSampler,
    ImageRecord,
    ImageTransform,
    LandmarkDataset,
    class_disjoint_split,
    read_label_csv,
    resolve_image_path,
)
from triplet_landmark.model import MODEL_NAME, create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Fine-tune {MODEL_NAME} for landmark retrieval."
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=Path("."))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/efficientnetv2_s_ft.pt"),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--use-projection", action="store_true")
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--pooling", choices=["avg", "gem"], default="avg")
    parser.add_argument("--gem-p", type=float, default=3.0)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-images-per-label", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--triplet-weight", type=float, default=0.2)
    parser.add_argument("--triplet-margin", type=float, default=0.2)
    parser.add_argument("--labels-per-batch", type=int, default=8)
    parser.add_argument("--images-per-label", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--select-best-triplet", action="store_true")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--max-val-triplets", type=int, default=1000)
    parser.add_argument("--hard-negatives-csv", type=Path, default=None)
    parser.add_argument("--hard-negative-batch-size", type=int, default=32)
    parser.add_argument("--hard-negative-ratio", type=float, default=0.7)
    parser.add_argument("--hard-negative-weight", type=float, default=0.5)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def batch_hard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    distance = 1.0 - embeddings @ embeddings.t()
    same_label = labels[:, None].eq(labels[None, :])
    eye = torch.eye(labels.numel(), dtype=torch.bool, device=labels.device)
    positive_mask = same_label & ~eye
    negative_mask = ~same_label
    valid = positive_mask.any(dim=1) & negative_mask.any(dim=1)
    if not valid.any():
        return embeddings.new_tensor(0.0)

    hardest_positive = distance.masked_fill(~positive_mask, -1.0).max(dim=1).values
    hardest_negative = distance.masked_fill(~negative_mask, 2.0).min(dim=1).values
    return F.relu(
        hardest_positive[valid] - hardest_negative[valid] + margin
    ).mean()


def load_initial_weights(
    model: torch.nn.Module,
    checkpoint_path: Path,
    device: torch.device,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    source_state = checkpoint.get("model_state", checkpoint)
    target_state = model.state_dict()
    compatible = {
        key: value
        for key, value in source_state.items()
        if key in target_state and target_state[key].shape == value.shape
    }
    if not compatible:
        raise ValueError(f"No compatible weights found in {checkpoint_path}")
    target_state.update(compatible)
    model.load_state_dict(target_state)
    print(
        f"Loaded {len(compatible)} tensors from {checkpoint_path}; "
        f"skipped {len(source_state) - len(compatible)}",
        flush=True,
    )


class HardNegativeTripletDataset(Dataset):
    def __init__(
        self,
        triplets: list[tuple[Path, str, Path]],
        positives_by_label: dict[str, list[Path]],
        transform: ImageTransform,
        seed: int,
    ) -> None:
        self.triplets = triplets
        self.positives_by_label = positives_by_label
        self.transform = transform
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        anchor_path, anchor_label, negative_path = self.triplets[index]
        positive_pool = self.positives_by_label[anchor_label]
        candidates = [path for path in positive_pool if path != anchor_path]
        if not candidates:
            candidates = positive_pool
        positive_path = self.rng.choice(candidates)

        with Image.open(anchor_path) as anchor_image:
            anchor = self.transform(anchor_image)
        with Image.open(positive_path) as positive_image:
            positive = self.transform(positive_image)
        with Image.open(negative_path) as negative_image:
            negative = self.transform(negative_image)
        return anchor, positive, negative


def read_hard_negative_csv(
    csv_path: Path,
    image_root: Path,
    records: list[ImageRecord],
) -> list[tuple[Path, str, Path]]:
    labels = {record.label for record in records}
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"anchor_path", "anchor_label", "negative_path"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing hard-negative columns in {csv_path}: {sorted(missing)}")

        triplets = []
        for row in reader:
            anchor_label = row["anchor_label"]
            if anchor_label not in labels:
                continue
            anchor_path = resolve_image_path(image_root, row["anchor_path"])
            negative_path = resolve_image_path(image_root, row["negative_path"])
            triplets.append((anchor_path, anchor_label, negative_path))

    if not triplets:
        raise ValueError(f"No usable hard negatives found in {csv_path}.")
    return triplets


def hard_negative_triplet_loss(
    anchor_embeddings: torch.Tensor,
    positive_embeddings: torch.Tensor,
    negative_embeddings: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    positive_distance = 1.0 - (anchor_embeddings * positive_embeddings).sum(dim=1)
    negative_distance = 1.0 - (anchor_embeddings * negative_embeddings).sum(dim=1)
    return F.relu(positive_distance - negative_distance + margin).mean()


def make_optimizer(
    model: torch.nn.Module,
    args: argparse.Namespace,
) -> torch.optim.Optimizer:
    backbone_params = []
    head_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(parameter)
        else:
            head_params.append(parameter)

    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )


def make_checkpoint(
    model: torch.nn.Module,
    label_to_index: dict[str, int],
    args: argparse.Namespace,
    epoch: int,
    validation_metrics: dict[str, float] | None = None,
) -> dict:
    return {
        "model_state": model.state_dict(),
        "label_to_index": label_to_index,
        "model_name": MODEL_NAME,
        "embedding_dim": model.embedding_dim,
        "image_size": MODEL_INPUT_SIZE,
        "mean": MODEL_MEAN,
        "std": MODEL_STD,
        "pooling": args.pooling,
        "gem_p": args.gem_p,
        "use_projection": args.use_projection,
        "epoch": epoch,
        "validation_metrics": validation_metrics,
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }


def save_checkpoint(payload: dict, output: Path, epoch: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    epoch_output = output.with_name(f"{output.stem}_epoch{epoch:02d}{output.suffix}")
    torch.save(payload, epoch_output)
    torch.save(payload, output)
    print(f"Saved checkpoint: {epoch_output}", flush=True)


def make_validation_triplets(
    records: list[ImageRecord],
    max_triplets: int,
    seed: int,
) -> list[tuple[Path, Path, Path]]:
    if max_triplets <= 0:
        raise ValueError("--max-val-triplets must be positive.")

    paths_by_label: dict[str, list[Path]] = defaultdict(list)
    for record in records:
        paths_by_label[record.label].append(record.path)
    labels = sorted(label for label, paths in paths_by_label.items() if len(paths) >= 2)
    if len(labels) < 2:
        raise ValueError("Triplet validation needs two labels with at least two images.")

    rng = random.Random(seed)
    triplets: list[tuple[Path, Path, Path]] = []
    while len(triplets) < max_triplets:
        for label in labels:
            anchor, positive = rng.sample(paths_by_label[label], 2)
            negative_label = rng.choice([candidate for candidate in labels if candidate != label])
            negative = rng.choice(paths_by_label[negative_label])
            triplets.append((anchor, positive, negative))
            if len(triplets) >= max_triplets:
                break
    return triplets


@torch.inference_mode()
def evaluate_validation_triplets(
    model: torch.nn.Module,
    triplets: list[tuple[Path, Path, Path]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    unique_paths = list(dict.fromkeys(path for triplet in triplets for path in triplet))
    validation_records = [
        ImageRecord(path=path, label="validation", label_index=0)
        for path in unique_paths
    ]
    dataset = LandmarkDataset(
        validation_records,
        ImageTransform(
            MODEL_INPUT_SIZE,
            train=False,
            mean=MODEL_MEAN,
            std=MODEL_STD,
        ),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model.eval()
    embeddings = []
    use_amp = device.type == "cuda"
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            batch_embeddings, _ = model(images)
        embeddings.extend(batch_embeddings.float().cpu())
    path_to_embedding = dict(zip(unique_paths, embeddings))

    sim_ap = torch.stack(
        [
            torch.dot(path_to_embedding[anchor], path_to_embedding[positive])
            for anchor, positive, _ in triplets
        ]
    )
    sim_an = torch.stack(
        [
            torch.dot(path_to_embedding[anchor], path_to_embedding[negative])
            for anchor, _, negative in triplets
        ]
    )
    return {
        "val_triplet_accuracy": float((sim_ap > sim_an).float().mean()),
        "mean_sim_ap": float(sim_ap.mean()),
        "mean_sim_an": float(sim_an.mean()),
        "mean_margin": float((sim_ap - sim_an).mean()),
    }


def main() -> None:
    args = parse_args()
    if args.labels_per_batch * args.images_per_label != args.batch_size:
        raise ValueError(
            "--batch-size must equal --labels-per-batch * --images-per-label"
        )
    if args.images_per_label < 2:
        raise ValueError("--images-per-label must be at least 2 for triplet loss")
    if not 0.0 <= args.hard_negative_ratio <= 1.0:
        raise ValueError("--hard-negative-ratio must be between 0 and 1.")
    if args.hard_negative_batch_size <= 0:
        raise ValueError("--hard-negative-batch-size must be positive.")
    if args.hard_negative_weight < 0.0:
        raise ValueError("--hard-negative-weight must be non-negative.")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records, label_to_index = read_label_csv(
        csv_path=args.csv,
        image_root=args.image_root,
        min_images_per_label=max(args.min_images_per_label, 2),
        limit=args.limit,
    )
    validation_triplets = None
    if args.select_best_triplet:
        records, val_records, label_to_index = class_disjoint_split(
            records,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
        validation_triplets = make_validation_triplets(
            val_records,
            max_triplets=args.max_val_triplets,
            seed=args.seed,
        )
    dataset = LandmarkDataset(
        records,
        ImageTransform(
            MODEL_INPUT_SIZE,
            train=True,
            mean=MODEL_MEAN,
            std=MODEL_STD,
        ),
    )
    train_transform = ImageTransform(
        MODEL_INPUT_SIZE,
        train=True,
        mean=MODEL_MEAN,
        std=MODEL_STD,
    )
    hard_loader = None
    hard_iterator = None
    if args.hard_negatives_csv is not None:
        positives_by_label: dict[str, list[Path]] = defaultdict(list)
        for record in records:
            positives_by_label[record.label].append(record.path)
        hard_triplets = read_hard_negative_csv(
            args.hard_negatives_csv,
            args.image_root,
            records,
        )
        hard_dataset = HardNegativeTripletDataset(
            hard_triplets,
            positives_by_label,
            train_transform,
            seed=args.seed,
        )
        hard_loader = DataLoader(
            hard_dataset,
            batch_size=args.hard_negative_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=len(hard_dataset) >= args.hard_negative_batch_size,
        )
        hard_iterator = iter(hard_loader)
    sampler = BalancedBatchSampler(
        records=records,
        labels_per_batch=args.labels_per_batch,
        images_per_label=args.images_per_label,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = create_model(
        num_classes=len(label_to_index),
        pretrained=args.pretrained,
        embedding_dim=args.embedding_dim,
        pooling=args.pooling,
        gem_p=args.gem_p,
        use_projection=args.use_projection,
    ).to(device)
    if args.init_checkpoint is not None:
        load_initial_weights(model, args.init_checkpoint, device)

    optimizer = make_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"model={MODEL_NAME} images={len(records)} labels={len(label_to_index)} "
        f"input={MODEL_INPUT_SIZE} batch={args.batch_size} device={device} "
        f"pooling={args.pooling} use_projection={args.use_projection} "
        f"hard_negatives={args.hard_negatives_csv is not None}",
        flush=True,
    )
    last_output = args.output.with_name(f"{args.output.stem}_last{args.output.suffix}")
    best_accuracy = -1.0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_triplet = 0.0
        total_hard = 0.0
        total_seen = 0
        hard_seen = 0
        for step, (images, labels) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                embeddings, logits = model(images)
                ce_loss = F.cross_entropy(logits, labels)
                triplet_loss = batch_hard_triplet_loss(
                    embeddings,
                    labels,
                    args.triplet_margin,
                )
                hard_loss = embeddings.new_tensor(0.0)
                use_hard_batch = (
                    hard_loader is not None
                    and hard_iterator is not None
                    and random.random() < args.hard_negative_ratio
                )
                if use_hard_batch:
                    try:
                        hard_anchor, hard_positive, hard_negative = next(hard_iterator)
                    except StopIteration:
                        hard_iterator = iter(hard_loader)
                        hard_anchor, hard_positive, hard_negative = next(hard_iterator)
                    hard_images = torch.cat(
                        [hard_anchor, hard_positive, hard_negative],
                        dim=0,
                    ).to(device, non_blocking=True)
                    hard_embeddings, _ = model(hard_images)
                    anchor_embeddings, positive_embeddings, negative_embeddings = (
                        hard_embeddings.chunk(3, dim=0)
                    )
                    hard_loss = hard_negative_triplet_loss(
                        anchor_embeddings,
                        positive_embeddings,
                        negative_embeddings,
                        args.triplet_margin,
                    )
                    hard_seen += hard_anchor.size(0)
                loss = (
                    ce_loss
                    + args.triplet_weight * triplet_loss
                    + args.hard_negative_weight * hard_loss
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            seen = images.size(0)
            total_loss += loss.item() * seen
            total_ce += ce_loss.item() * seen
            total_triplet += triplet_loss.item() * seen
            total_hard += hard_loss.item() * seen
            total_seen += seen
            if args.log_every > 0 and step % args.log_every == 0:
                print(
                    f"epoch={epoch} step={step}/{len(loader)} "
                    f"loss={loss.item():.5f} ce={ce_loss.item():.5f} "
                    f"triplet={triplet_loss.item():.5f} "
                    f"hard={hard_loss.item():.5f}",
                    flush=True,
                )

        scheduler.step()
        print(
            f"epoch={epoch} loss={total_loss / total_seen:.5f} "
            f"ce={total_ce / total_seen:.5f} "
            f"triplet={total_triplet / total_seen:.5f} "
            f"hard={total_hard / total_seen:.5f} "
            f"hard_samples={hard_seen}",
            flush=True,
        )
        if validation_triplets is None:
            save_checkpoint(
                make_checkpoint(model, label_to_index, args, epoch),
                args.output,
                epoch,
            )
            continue

        metrics = evaluate_validation_triplets(model, validation_triplets, args, device)
        payload = make_checkpoint(model, label_to_index, args, epoch, metrics)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, last_output)
        if metrics["val_triplet_accuracy"] > best_accuracy:
            best_accuracy = metrics["val_triplet_accuracy"]
            best_epoch = epoch
            torch.save(payload, args.output)
        print(
            f"epoch={epoch} val_triplet_accuracy="
            f"{metrics['val_triplet_accuracy']:.6f} "
            f"mean_sim_ap={metrics['mean_sim_ap']:.6f} "
            f"mean_sim_an={metrics['mean_sim_an']:.6f} "
            f"mean_margin={metrics['mean_margin']:.6f} "
            f"best_epoch={best_epoch}",
            flush=True,
        )

    if validation_triplets is not None:
        print(
            f"Selected best triplet checkpoint: {args.output} "
            f"(epoch={best_epoch}, accuracy={best_accuracy:.6f})",
            flush=True,
        )
        print(f"Saved last epoch checkpoint: {last_output}", flush=True)


if __name__ == "__main__":
    main()
