from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from labels import CLASS_TO_INDEX

REQUIRED_COLUMNS = ("image_id", "lesion_id", "dx")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def discover_images(image_dirs: tuple[Path, ...] | list[Path]) -> dict[str, Path]:
    """Index images by image_id across all supplied HAM10000 image directories."""
    images: dict[str, Path] = {}
    for image_dir in image_dirs:
        image_dir = Path(image_dir)
        if not image_dir.is_dir():
            raise FileNotFoundError(f"HAM10000 image directory not found: {image_dir}")

        for path in image_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            image_id = path.stem
            if image_id in images:
                raise ValueError(
                    f"Image ID {image_id!r} occurs in multiple files: "
                    f"{images[image_id]} and {path}"
                )
            images[image_id] = path
    return images


def load_metadata(
    metadata_path: Path,
    image_dirs: tuple[Path, ...] | list[Path],
) -> pd.DataFrame:
    """Read HAM10000 metadata and attach each row to its discovered image."""
    metadata_path = Path(metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"HAM10000 metadata CSV not found: {metadata_path}")

    metadata = pd.read_csv(metadata_path, dtype=str)
    missing_columns = set(REQUIRED_COLUMNS).difference(metadata.columns)
    if missing_columns:
        raise ValueError(
            "Metadata is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    metadata = metadata.loc[:, list(REQUIRED_COLUMNS)].copy()
    for column in REQUIRED_COLUMNS:
        metadata[column] = metadata[column].str.strip()
        if metadata[column].isna().any() or metadata[column].eq("").any():
            raise ValueError(f"Metadata column {column!r} contains empty values")

    metadata["dx"] = metadata["dx"].str.lower()
    invalid_labels = sorted(set(metadata["dx"]).difference(CLASS_TO_INDEX))
    if invalid_labels:
        raise ValueError(f"Unsupported HAM10000 diagnosis labels: {invalid_labels}")
    missing_labels = sorted(set(CLASS_TO_INDEX).difference(metadata["dx"]))
    if missing_labels:
        raise ValueError(f"Metadata is missing diagnosis classes: {missing_labels}")

    duplicated_ids = metadata.loc[
        metadata["image_id"].duplicated(keep=False), "image_id"
    ].unique()
    if len(duplicated_ids):
        raise ValueError(
            "Metadata contains duplicate image_id values: "
            + ", ".join(duplicated_ids[:10])
        )

    image_index = discover_images(image_dirs)
    missing_images = sorted(set(metadata["image_id"]).difference(image_index))
    if missing_images:
        raise FileNotFoundError(
            f"No image file found for {len(missing_images)} metadata row(s); "
            f"examples: {missing_images[:10]}"
        )

    metadata["image_path"] = metadata["image_id"].map(
        lambda image_id: str(image_index[image_id])
    )
    metadata["label"] = metadata["dx"].map(CLASS_TO_INDEX).astype(int)
    return metadata


def split_by_lesion(
    metadata: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign 70/15/15 train/validation/test splits without lesion leakage."""
    lesion_labels = metadata.loc[:, ["lesion_id", "dx"]].drop_duplicates()
    labels_per_lesion = lesion_labels.groupby("lesion_id")["dx"].nunique()
    conflicting = labels_per_lesion[labels_per_lesion != 1].index.tolist()
    if conflicting:
        raise ValueError(
            "Each lesion_id must have exactly one diagnosis; conflicting IDs: "
            + ", ".join(conflicting[:10])
        )

    lesion_labels = (
        lesion_labels.drop_duplicates("lesion_id")
        .sort_values("lesion_id")
        .reset_index(drop=True)
    )
    counts = lesion_labels["dx"].value_counts()
    too_small = counts[counts < 4]
    if not too_small.empty:
        raise ValueError(
            "At least four distinct lesions per diagnosis are required for "
            "stratified train/validation/test splitting; insufficient classes: "
            + ", ".join(too_small.index.tolist())
        )

    train_lesions, remaining_lesions = train_test_split(
        lesion_labels,
        test_size=0.30,
        random_state=seed,
        stratify=lesion_labels["dx"],
    )
    validation_lesions, test_lesions = train_test_split(
        remaining_lesions,
        test_size=0.50,
        random_state=seed,
        stratify=remaining_lesions["dx"],
    )

    split_by_id = {
        **dict.fromkeys(train_lesions["lesion_id"], "train"),
        **dict.fromkeys(validation_lesions["lesion_id"], "validation"),
        **dict.fromkeys(test_lesions["lesion_id"], "test"),
    }
    result = metadata.copy()
    result["split"] = result["lesion_id"].map(split_by_id)
    if result["split"].isna().any():
        raise RuntimeError("One or more metadata rows were not assigned a split")
    return result


class Ham10000Dataset(Dataset):
    def __init__(self, rows: pd.DataFrame, transform=None):
        self.rows = rows.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        with Image.open(row["image_path"]) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["label"])
