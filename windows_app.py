from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
CONFIG_PATH = ROOT / ".windows_app_config.json"


def load_config() -> dict[str, str]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        with CONFIG_PATH.open(encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): str(value) for key, value in payload.items()}


def save_config(config: dict[str, str]) -> None:
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def default_dataset_root() -> str:
    return load_config().get("dataset_root", "D:\\datasets\\triplet")


def dataset_path(*parts: str) -> str:
    return str(Path(default_dataset_root()).joinpath(*parts))


def default_checkpoint() -> str:
    return load_config().get(
        "best_checkpoint",
        "checkpoints\\efficientnetv2_s_gem_best.pt",
    )


def ask_text(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{label}{suffix}: ").strip().strip('"')
    return value or default


def ask_int(label: str, default: int) -> int:
    while True:
        value = ask_text(label, str(default))
        try:
            return int(value)
        except ValueError:
            print("Enter an integer.")


def ask_float_text(label: str, default: str) -> str:
    while True:
        value = ask_text(label, default)
        try:
            float(value)
            return value
        except ValueError:
            print("Enter a number, for example 0.0003 or 1e-5.")


def ask_yes_no(label: str, default: bool) -> bool:
    default_text = "Y/n" if default else "y/N"
    while True:
        value = input(f"{label} [{default_text}]: ").strip().lower()
        if not value:
            return default
        if value in {"y", "yes"}:
            return True
        if value in {"n", "no"}:
            return False
        print("Enter y or n.")


def run_command(args: list[str]) -> bool:
    print("\nCommand:")
    print(subprocess.list2cmdline(args))
    print()
    try:
        subprocess.run(args, cwd=ROOT, check=True)
    except OSError as exc:
        print(f"\nCould not start command: {exc}")
        input("\nPress Enter to return to the menu.")
        return False
    except subprocess.CalledProcessError as exc:
        print(f"\nCommand failed with exit code {exc.returncode}.")
        input("\nPress Enter to return to the menu.")
        return False
    input("\nPress Enter to return to the menu.")
    return True


def script_path(name: str) -> str:
    return str(ROOT / "scripts" / name)


def print_training_path_examples() -> None:
    print("Path examples:")
    print(f"  Label CSV: {dataset_path('gldv2', 'train_10gb_labels.csv')}")
    print(f"  Image root: {dataset_path('gldv2')}")
    print("  Label CSV: D:\\datasets\\triplet\\gldv2\\train_10gb_labels.csv")
    print("  Image root: D:\\datasets\\triplet\\gldv2")
    print("  Checkpoint: checkpoints\\efficientnetv2_s_gem_best.pt")


def print_validation_path_examples() -> None:
    print("Path examples:")
    print(f"  Triplets: {dataset_path('data', 'triplets.json')}")
    print(f"  Validation image root: {dataset_path('data', 'validation')}")
    print("  Score CSV: outputs\\efficientnetv2_s_scores.csv")


def install_requirements() -> None:
    run_command([PYTHON, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])


def check_gpu() -> None:
    run_command(["nvidia-smi"])


def set_dataset_root() -> None:
    dataset_root = ask_text("Dataset root", default_dataset_root())
    config = load_config()
    config["dataset_root"] = dataset_root
    save_config(config)
    print(f"Saved dataset root: {dataset_root}")
    input("\nPress Enter to return to the menu.")


def base_train_args(
    csv_path: str,
    image_root: str,
    output: str,
    epochs: int,
    batch_size: int,
    labels_per_batch: int,
    images_per_label: int,
    num_workers: int,
    lr: str,
    backbone_lr: str,
    pretrained: bool,
) -> list[str]:
    args = [
        PYTHON,
        script_path("train.py"),
        "--csv",
        csv_path,
        "--image-root",
        image_root,
        "--pooling",
        "gem",
        "--use-projection",
        "--embedding-dim",
        "512",
        "--select-best-triplet",
        "--val-fraction",
        "0.1",
        "--max-val-triplets",
        "1000",
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--labels-per-batch",
        str(labels_per_batch),
        "--images-per-label",
        str(images_per_label),
        "--num-workers",
        str(num_workers),
        "--lr",
        lr,
        "--backbone-lr",
        backbone_lr,
        "--triplet-weight",
        "0.2",
        "--triplet-margin",
        "0.2",
        "--output",
        output,
    ]
    if pretrained:
        args.append("--pretrained")
    return args


def train_4090() -> None:
    print("\nTrain EfficientNetV2-S on local RTX 4090")
    print_training_path_examples()
    csv_path = ask_text("Label CSV", dataset_path("gldv2", "train_10gb_labels.csv"))
    image_root = ask_text("Image root", dataset_path("gldv2"))
    epochs = ask_int("Epochs", 5)
    batch_size = ask_int("Batch size, must equal labels_per_batch * images_per_label", 64)
    labels_per_batch = ask_int("Labels per batch", 16)
    images_per_label = ask_int("Images per label", 4)
    num_workers = ask_int("Num workers", 8)
    lr = ask_float_text("Head/projection LR", "3e-4")
    backbone_lr = ask_float_text("Backbone LR", "3e-5")
    output = ask_text("Best checkpoint output", "checkpoints\\efficientnetv2_s_gem_best.pt")

    args = base_train_args(
        csv_path,
        image_root,
        output,
        epochs,
        batch_size,
        labels_per_batch,
        images_per_label,
        num_workers,
        lr,
        backbone_lr,
        True,
    )
    if run_command(args):
        config = load_config()
        config["best_checkpoint"] = output
        save_config(config)
        print(f"Saved default checkpoint: {output}")


def mine_hard_negatives() -> None:
    print("\nMine hard negatives")
    print("Use only GLDv2 training data here. Do not point this at scoring/validation data.")
    print_training_path_examples()
    checkpoint = ask_text("Checkpoint", default_checkpoint())
    csv_path = ask_text("Label CSV", dataset_path("gldv2", "train_10gb_labels.csv"))
    image_root = ask_text("Image root", dataset_path("gldv2"))
    top_k = ask_int("Top-K negatives per anchor", 20)
    batch_size = ask_int("Embedding batch size", 128)
    chunk_size = ask_int("Similarity chunk size", 512)
    limit = ask_text("Limit rows, empty for all", "")
    output = ask_text("Output hard-negative CSV", "outputs\\hard_negatives.csv")

    args = [
        PYTHON,
        script_path("mine_hard_negatives.py"),
        "--checkpoint",
        checkpoint,
        "--csv",
        csv_path,
        "--image-root",
        image_root,
        "--top-k",
        str(top_k),
        "--batch-size",
        str(batch_size),
        "--chunk-size",
        str(chunk_size),
        "--output",
        output,
    ]
    if limit:
        args.extend(["--limit", limit])
    run_command(args)


def hard_negative_finetune() -> None:
    print("\nHard-negative fine-tune")
    print("Risk: this improves retrieval but is invalid if the hard-negative CSV was made from scoring/validation data.")
    confirmation = ask_text("Type GLDV2 to confirm this CSV was mined only from GLDv2 training images", "")
    if confirmation != "GLDV2":
        print("Cancelled.")
        input("\nPress Enter to return to the menu.")
        return

    print_training_path_examples()
    csv_path = ask_text("Label CSV", dataset_path("gldv2", "train_10gb_labels.csv"))
    image_root = ask_text("Image root", dataset_path("gldv2"))
    init_checkpoint = ask_text("Init checkpoint", default_checkpoint())
    hard_csv = ask_text("Hard-negative CSV", "outputs\\hard_negatives.csv")
    epochs = ask_int("Epochs", 5)
    batch_size = ask_int("Batch size, must equal labels_per_batch * images_per_label", 64)
    labels_per_batch = ask_int("Labels per batch", 16)
    images_per_label = ask_int("Images per label", 4)
    num_workers = ask_int("Num workers", 8)
    hard_batch_size = ask_int("Hard-negative batch size", 64)
    hard_ratio = ask_float_text("Hard-negative ratio", "0.7")
    hard_weight = ask_float_text("Hard-negative loss weight", "0.5")
    lr = ask_float_text("Head/projection LR", "5e-5")
    backbone_lr = ask_float_text("Backbone LR", "1e-5")
    output = ask_text("Fine-tuned best checkpoint output", "checkpoints\\efficientnetv2_s_hard_best.pt")

    args = base_train_args(
        csv_path,
        image_root,
        output,
        epochs,
        batch_size,
        labels_per_batch,
        images_per_label,
        num_workers,
        lr,
        backbone_lr,
        False,
    )
    args.extend(
        [
            "--init-checkpoint",
            init_checkpoint,
            "--hard-negatives-csv",
            hard_csv,
            "--hard-negative-batch-size",
            str(hard_batch_size),
            "--hard-negative-ratio",
            hard_ratio,
            "--hard-negative-weight",
            hard_weight,
        ]
    )
    if run_command(args):
        config = load_config()
        config["best_checkpoint"] = output
        save_config(config)
        print(f"Saved default checkpoint: {output}")


def predict() -> None:
    print("\nPredict triplets")
    print_validation_path_examples()
    checkpoint = ask_text("Checkpoint", default_checkpoint())
    triplets = ask_text("Triplets JSON/CSV", dataset_path("data", "triplets.json"))
    image_root = ask_text("Validation image root", dataset_path("data", "validation"))
    tta = ask_text("TTA: none, flip, or five_crop", "flip")
    batch_size = ask_int("Batch size", 128)
    output = ask_text("Output score CSV", "outputs\\efficientnetv2_s_scores.csv")
    save_db = ask_text("Optional embedding DB output, empty to skip", "")

    args = [
        PYTHON,
        script_path("predict_triplets.py"),
        "--checkpoint",
        checkpoint,
        "--triplets",
        triplets,
        "--image-root",
        image_root,
        "--tta",
        tta,
        "--batch-size",
        str(batch_size),
        "--output",
        output,
    ]
    if save_db:
        args.extend(["--save-embedding-db", save_db])
    run_command(args)


def predict_from_db() -> None:
    print("\nPredict from embedding DB")
    print_validation_path_examples()
    embedding_db = ask_text("Embedding DB", "embedding_db\\validation_flip.pt")
    triplets = ask_text("Triplets JSON/CSV", dataset_path("data", "triplets.json"))
    image_root = ask_text("Validation image root", dataset_path("data", "validation"))
    output = ask_text("Output score CSV", "outputs\\db_scores.csv")

    run_command(
        [
            PYTHON,
            script_path("predict_triplets.py"),
            "--embedding-db",
            embedding_db,
            "--triplets",
            triplets,
            "--image-root",
            image_root,
            "--output",
            output,
        ]
    )


def evaluate() -> None:
    print("\nEvaluate score CSV")
    scores = ask_text("Score CSV", "outputs\\efficientnetv2_s_scores.csv")
    run_command([PYTHON, script_path("evaluate_scores.py"), "--scores", scores])


def print_menu() -> None:
    print("\nEfficientNetV2-S RTX 4090 Terminal")
    print(f"Dataset root: {default_dataset_root()}")
    print(f"Default checkpoint: {default_checkpoint()}")
    print("1. Install requirements")
    print("2. Check NVIDIA GPU")
    print("3. Set dataset root")
    print("4. Train baseline GeM/projection")
    print("5. Mine hard negatives")
    print("6. Hard-negative fine-tune")
    print("7. Predict triplets")
    print("8. Predict from embedding DB")
    print("9. Evaluate score CSV")
    print("0. Exit")


def main() -> None:
    parser = argparse.ArgumentParser(description="Windows terminal launcher for EfficientNetV2-S training.")
    parser.add_argument("--list-actions", action="store_true")
    args = parser.parse_args()
    if args.list_actions:
        print_menu()
        return

    actions = {
        "1": install_requirements,
        "2": check_gpu,
        "3": set_dataset_root,
        "4": train_4090,
        "5": mine_hard_negatives,
        "6": hard_negative_finetune,
        "7": predict,
        "8": predict_from_db,
        "9": evaluate,
    }
    while True:
        print_menu()
        choice = input("Select: ").strip()
        if choice == "0":
            return
        action = actions.get(choice)
        if action is None:
            print("Unknown menu item.")
            continue
        action()


if __name__ == "__main__":
    main()
