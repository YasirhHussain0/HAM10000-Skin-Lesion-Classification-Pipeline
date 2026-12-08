import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import (
    CHECKPOINT_PATH,
    CLASS_MAPPING_PATH,
    CONFUSION_MATRIX_PATH,
    IMAGE_DIRS,
    METRICS_PATH,
    METADATA_PATH,
    RANDOM_SEED,
)
from evaluation import evaluate_model, save_confusion_matrix
from ham10000_data import Ham10000Dataset, load_metadata, split_by_lesion
from labels import CLASS_DISPLAY_NAMES, CLASS_NAMES, CLASS_TO_INDEX
from models import MobileNetV2Model
from transforms import eval_data_transform, train_data_transform


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(rows, transform, batch_size, shuffle, workers):
    return DataLoader(
        Ham10000Dataset(rows, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def train_epoch(model, loader, optimizer, loss_function, device, freeze_features):
    model.train()
    if freeze_features:
        model.model.features.eval()
    total_loss = 0.0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
    return total_loss / len(loader.dataset)


def save_checkpoint(path, model, epoch, validation_metrics, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": list(CLASS_NAMES),
            "class_to_index": CLASS_TO_INDEX,
            "epoch": epoch,
            "validation_metrics": validation_metrics,
            "seed": seed,
        },
        path,
    )


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = load_metadata(args.metadata, args.image_dirs)
    metadata = split_by_lesion(metadata, seed=args.seed)

    train_rows = metadata[metadata["split"] == "train"]
    validation_rows = metadata[metadata["split"] == "validation"]
    test_rows = metadata[metadata["split"] == "test"]
    train_loader = make_loader(
        train_rows, train_data_transform, args.batch_size, True, args.workers
    )
    validation_loader = make_loader(
        validation_rows, eval_data_transform, args.batch_size, False, args.workers
    )
    test_loader = make_loader(
        test_rows, eval_data_transform, args.batch_size, False, args.workers
    )

    model = MobileNetV2Model(num_classes=len(CLASS_NAMES), pretrained=True).to(device)
    loss_function = nn.CrossEntropyLoss()
    best_f1 = -1.0
    epoch_number = 0

    for phase, epochs, learning_rate in (
        ("classifier", args.epochs, args.head_learning_rate),
        ("fine_tune", args.fine_tune_epochs, args.fine_tune_learning_rate),
    ):
        if epochs == 0:
            continue
        model.set_feature_extractor_trainable(phase == "fine_tune")
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=learning_rate,
        )
        for phase_epoch in range(1, epochs + 1):
            epoch_number += 1
            average_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                loss_function,
                device,
                freeze_features=phase == "classifier",
            )
            validation_metrics = evaluate_model(
                model, validation_loader, device, CLASS_NAMES
            )
            print(
                f"{phase} epoch {phase_epoch}/{epochs} "
                f"loss={average_loss:.4f} "
                f"validation_macro_f1={validation_metrics['f1_macro']:.4f}"
            )
            if validation_metrics["f1_macro"] > best_f1:
                best_f1 = validation_metrics["f1_macro"]
                save_checkpoint(
                    args.checkpoint,
                    model,
                    epoch_number,
                    validation_metrics,
                    args.seed,
                )

    if best_f1 < 0:
        raise ValueError("At least one classifier or fine-tuning epoch is required")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate_model(model, test_loader, device, CLASS_NAMES)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.class_mapping.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    with open(args.class_mapping, "w", encoding="utf-8") as file:
        json.dump(
            {
                name: {
                    "index": CLASS_TO_INDEX[name],
                    "display_name": CLASS_DISPLAY_NAMES[name],
                }
                for name in CLASS_NAMES
            },
            file,
            indent=2,
        )
    with open(args.metrics, "w", encoding="utf-8") as file:
        json.dump(
            {
                "test_metrics": test_metrics,
                "best_validation_macro_f1": best_f1,
                "best_checkpoint_epoch": checkpoint["epoch"],
                "seed": args.seed,
            },
            file,
            indent=2,
        )
    save_confusion_matrix(args.confusion_matrix, test_metrics)
    print(f"Test metrics saved to {args.metrics}")
    print(f"Best checkpoint saved to {args.checkpoint}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a HAM10000 MobileNetV2 classifier."
    )
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--image-dirs", type=Path, nargs="+", default=IMAGE_DIRS)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--class-mapping", type=Path, default=CLASS_MAPPING_PATH)
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH)
    parser.add_argument(
        "--confusion-matrix", type=Path, default=CONFUSION_MATRIX_PATH
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
