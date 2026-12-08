# HAM10000 Skin Lesion Classification Pipeline

An educational computer-vision pipeline for classifying dermatoscopic skin-lesion images into the seven diagnostic categories represented by HAM10000. It includes metadata and image discovery, leakage-aware data splitting, MobileNetV2 transfer learning, quantitative evaluation, and an optional Flask upload interface.

> **Medical disclaimer:** This project is for research and educational purposes only. Its predictions are not a medical diagnosis and must not be used to guide clinical decisions. Seek advice from a qualified healthcare professional for medical concerns.

No HAM10000 training results or trained weights are included until training is run with the dataset.

## Categories

The pipeline uses this stable output order:

| Code | Display name |
| --- | --- |
| `akiec` | Actinic keratoses / intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like lesions |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevi |
| `vasc` | Vascular lesions |

The ordered mapping is defined in `labels.py` and is also written to `models/class_mapping.json` for inference and reference.

## Pipeline overview

1. Read the HAM10000 metadata CSV and validate its `image_id`, `lesion_id`, and `dx` columns.
2. Discover image files recursively across both image directories, then join them to metadata by `image_id`.
3. Assign train, validation, and test splits at the `lesion_id` level, stratified by diagnosis and seeded for repeatability. Images of the same lesion therefore cannot leak across subsets. Target proportions are 70/15/15.
4. Resize images to 224 × 224, apply random geometric/color augmentation to training data, and normalize all images with ImageNet statistics.
5. Train a TorchVision MobileNetV2 initialized with ImageNet weights. The classifier head is trained first with the feature extractor frozen, followed by optional fine-tuning.
6. Select the checkpoint with the best validation macro-F1, then evaluate once on the held-out test split. Accuracy, macro precision/recall/F1, weighted-F1, and a confusion matrix are saved to disk.
7. Optionally serve the saved model through Flask. The browser upload and prediction interface displays a class and confidence together with the medical disclaimer.

## Dataset setup

Obtain HAM10000 from the [Harvard Dataverse record](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) and follow its terms of use. Extract the metadata CSV and both image archives into this layout:

```text
data/
└── HAM10000/
    ├── HAM10000_metadata.csv
    ├── HAM10000_images_part_1/
    │   └── *.jpg
    └── HAM10000_images_part_2/
        └── *.jpg
```

By default, the pipeline looks in these locations. Paths can also be supplied explicitly to `train.py`. The image folders may contain nested directories; discovery searches recursively and detects duplicate IDs, missing files, duplicate metadata rows, and unsupported diagnosis labels.

## Install

Use Python 3.10 or later and create a virtual environment. From the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you need a specific CUDA-enabled PyTorch build, install the matching `torch` and `torchvision` packages using the official PyTorch installation selector before installing the remaining requirements.

## Train and evaluate

From the project directory, run:

```powershell
python train.py --metadata data/HAM10000/HAM10000_metadata.csv --image-dirs data/HAM10000/HAM10000_images_part_1 data/HAM10000/HAM10000_images_part_2
```

The defaults use a seed of 42, batch size 32, five classifier epochs, and five fine-tuning epochs. Example options:

```powershell
python train.py --epochs 8 --fine-tune-epochs 3 --batch-size 16 --workers 0 --seed 42
```

The first run may download pretrained ImageNet weights from TorchVision. Training uses CUDA when available and otherwise runs on CPU. Dataset files and generated model artifacts are not bundled in this repository.

Successful training writes:

- `models/ham10000_mobilenet_v2.pt` — best validation macro-F1 model checkpoint, class order, seed, epoch, and validation metrics.
- `models/class_mapping.json` — class codes, indices, and display names.
- `models/evaluation_metrics.json` — held-out test metrics and the best validation macro-F1.
- `models/confusion_matrix.csv` — test confusion matrix with named rows and columns.

Metrics are produced only by an actual training/evaluation run. The project does not claim a pretrained HAM10000 checkpoint or a particular accuracy.

## Run the web application

After training has produced the checkpoint and class mapping:

```powershell
python api.py
```

Open `http://127.0.0.1:5000/`, select or drag in an image, and click **Classify Image**. The backend accepts a `multipart/form-data` field named `file` at `POST /predict`. Invalid or missing images return HTTP 400; if training has not produced a checkpoint, prediction returns HTTP 503 with an explanatory error.

Example request:

```powershell
curl.exe -X POST -F "file=@lesion.jpg" http://127.0.0.1:5000/predict
```

Response shape:

```json
{
  "class_code": "mel",
  "class_name": "Melanoma",
  "probability": 0.82,
  "disclaimer": "Research and educational use only. This prediction is not a medical diagnosis."
}
```

The confidence is the model's softmax output; it is not a calibrated probability or a medical diagnosis.

## Tests

Run the focused automated tests with:

```powershell
python -m pytest
```

Tests use small generated image fixtures and do not require downloading HAM10000 or ImageNet weights.

## Project structure

```text
├── api.py                    # Flask routes and checkpoint-backed inference
├── config.py                 # Dataset and artifact paths
├── evaluation.py             # Classification metrics and confusion matrix
├── ham10000_data.py          # Metadata, image discovery, splits, and Dataset
├── labels.py                 # Seven ordered diagnosis labels
├── models.py                 # ImageNet-pretrained MobileNetV2 classifier
├── train.py                  # Reproducible training, fine-tuning, and evaluation
├── transforms.py             # Augmentation and evaluation preprocessing
├── models/
│   └── class_mapping.json    # Label mapping; checkpoint is generated by training
├── templates/
│   └── index.html            # Upload, preview, prediction, and disclaimer UI
├── tests/
│   ├── test_api.py
│   └── test_ham10000.py
└── requirements.txt
```

## Limitations

- HAM10000 categories are dataset labels, not a complete clinical diagnostic system.
- The model requires validation on data representative of its intended use; performance can vary with image source, skin tone, acquisition conditions, and class distribution.
- The test metrics are only valid for the held-out lesion-level split and should not be interpreted as clinical performance.
- The upload endpoint is a local development prototype. Production deployment requires appropriate security, privacy, access controls, and clinical governance.
