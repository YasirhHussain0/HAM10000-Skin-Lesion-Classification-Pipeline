from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from evaluation import calculate_metrics
from ham10000_data import Ham10000Dataset, load_metadata, split_by_lesion
from labels import CLASS_NAMES
from models import MobileNetV2Model


@pytest.fixture
def ham10000_files(tmp_path):
    image_dirs = [tmp_path / "part_1", tmp_path / "part_2"]
    for image_dir in image_dirs:
        image_dir.mkdir()

    rows = []
    for class_name in CLASS_NAMES:
        for lesion_number in range(10):
            lesion_id = f"{class_name}_{lesion_number}"
            image_id = f"image_{class_name}_{lesion_number}"
            image_dir = image_dirs[lesion_number % len(image_dirs)]
            Image.new("RGB", (12, 12), color=(100, 120, 140)).save(
                image_dir / f"{image_id}.jpg"
            )
            rows.append(
                {"image_id": image_id, "lesion_id": lesion_id, "dx": class_name}
            )
            if lesion_number == 0:
                second_image_id = f"{image_id}_detail"
                Image.new("RGB", (12, 12), color=(140, 120, 100)).save(
                    image_dirs[(lesion_number + 1) % len(image_dirs)]
                    / f"{second_image_id}.jpg"
                )
                rows.append(
                    {
                        "image_id": second_image_id,
                        "lesion_id": lesion_id,
                        "dx": class_name,
                    }
                )

    metadata_path = tmp_path / "HAM10000_metadata.csv"
    pd.DataFrame(rows).to_csv(metadata_path, index=False)
    return metadata_path, tuple(image_dirs)


def test_metadata_discovers_images_from_both_directories(ham10000_files):
    metadata_path, image_dirs = ham10000_files

    metadata = load_metadata(metadata_path, image_dirs)

    assert len(metadata) == 77
    assert set(metadata["dx"]) == set(CLASS_NAMES)
    assert all(Path(path).is_file() for path in metadata["image_path"])
    sample, label = Ham10000Dataset(metadata.iloc[:1])[0]
    assert sample.mode == "RGB"
    assert 0 <= label < len(CLASS_NAMES)


def test_lesion_split_is_deterministic_and_has_no_leakage(ham10000_files):
    metadata_path, image_dirs = ham10000_files
    metadata = load_metadata(metadata_path, image_dirs)

    first = split_by_lesion(metadata, seed=19)
    second = split_by_lesion(metadata, seed=19)

    assert first["split"].tolist() == second["split"].tolist()
    lesion_splits = first.groupby("lesion_id")["split"].nunique()
    assert lesion_splits.max() == 1
    split_names = set(first["split"])
    assert split_names == {"train", "validation", "test"}
    lesion_counts = first.drop_duplicates("lesion_id")["split"].value_counts(
        normalize=True
    )
    expected_ratios = {"train": 0.70, "validation": 0.15, "test": 0.15}
    assert all(
        abs(lesion_counts[name] - expected) < 0.06
        for name, expected in expected_ratios.items()
    )


def test_split_rejects_lesion_ids_with_conflicting_diagnoses():
    metadata = pd.DataFrame(
        [
            {"lesion_id": "shared", "dx": "akiec"},
            {"lesion_id": "shared", "dx": "bcc"},
        ]
    )

    with pytest.raises(ValueError, match="exactly one diagnosis"):
        split_by_lesion(metadata)


def test_metrics_include_requested_scores_and_confusion_matrix():
    metrics = calculate_metrics([0, 1, 1], [0, 0, 1], CLASS_NAMES)

    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert "precision_macro" in metrics
    assert "recall_macro" in metrics
    assert "f1_macro" in metrics
    assert "f1_weighted" in metrics
    assert len(metrics["confusion_matrix"]) == len(CLASS_NAMES)
    assert len(metrics["confusion_matrix"][0]) == len(CLASS_NAMES)


def test_mobilenet_classifier_has_seven_outputs_without_downloading_weights():
    model = MobileNetV2Model(num_classes=len(CLASS_NAMES), pretrained=False)
    logits = model(torch.zeros(1, 3, 224, 224))

    assert logits.shape == (1, 7)
