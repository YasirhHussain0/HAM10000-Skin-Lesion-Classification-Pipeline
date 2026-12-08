import csv

import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def calculate_metrics(y_true, y_pred, class_names):
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(
                y_true, y_pred, labels=labels, average="weighted", zero_division=0
            )
        ),
        "confusion_matrix": matrix.tolist(),
        "class_names": list(class_names),
    }


def evaluate_model(model, data_loader, device, class_names):
    model.eval()
    all_targets = []
    all_predictions = []
    with torch.inference_mode():
        for images, targets in data_loader:
            logits = model(images.to(device))
            all_targets.extend(targets.tolist())
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return calculate_metrics(all_targets, all_predictions, class_names)


def save_confusion_matrix(path, metrics):
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        class_names = metrics["class_names"]
        writer.writerow(["actual/predicted", *class_names])
        for class_name, row in zip(class_names, metrics["confusion_matrix"]):
            writer.writerow([class_name, *row])
