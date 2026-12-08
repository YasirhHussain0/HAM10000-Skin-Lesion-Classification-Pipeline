# HAM10000 Skin Lesion Classification Pipeline

This project trains an image classifier to recognize seven categories of skin lesions from HAM10000 dermatoscopic images. It includes data preparation, model training and evaluation, and a small Flask web application for trying the trained model.

This is a research and educational project only. Its predictions are not a medical diagnosis and must not be used to make healthcare decisions. Please speak with a qualified healthcare professional about medical concerns.

## Dataset and categories

The project uses the HAM10000 dataset, available from the [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T). It contains 10,015 images and metadata, including image IDs, lesion IDs, and diagnosis labels. Please follow the dataset's terms of use.

The classifier recognizes these seven categories:

- `akiec`: actinic keratoses and intraepithelial carcinoma
- `bcc`: basal cell carcinoma
- `bkl`: benign keratosis-like lesions
- `df`: dermatofibroma
- `mel`: melanoma
- `nv`: melanocytic nevi
- `vasc`: vascular lesions

Download and extract the metadata and image files under the project's `data` folder. The metadata file should be named `HAM10000_metadata.csv`. Put the images in `data\HAM10000\HAM10000_images_part_1` and `data\HAM10000\HAM10000_images_part_2`. The metadata should be at `data\HAM10000\HAM10000_metadata.csv`.

The data loader matches metadata to images by `image_id`. It checks for missing or duplicate image IDs and unsupported diagnosis labels. It splits the data by `lesion_id` into training, validation, and test sets, so images of the same lesion do not appear in more than one set. The target split is 70%, 15%, and 15%, respectively.

## How the project works

Images are resized to 224 by 224 pixels and normalized using ImageNet statistics. Training images also receive random flips, rotations, and color changes to help the model generalize.

The model is MobileNetV2 with ImageNet pretrained weights. Training first updates the new seven-class output layer, then fine-tunes the feature extractor. The checkpoint with the best validation macro-F1 is saved and evaluated on the held-out test set.

Evaluation reports accuracy, macro precision, macro recall, macro-F1, weighted-F1, and a confusion matrix. Results are written to files when training runs; this repository does not claim a particular model accuracy.

## Tools and technologies

- Python for the data and application code
- PyTorch and TorchVision for the model and training
- Pandas and scikit-learn for data handling, splitting, and evaluation
- Pillow for loading and preparing images
- Flask for the web server and prediction API
- HTML, CSS, and JavaScript for the upload page
- Pytest for automated tests

## Install

Use Python 3.10 or later. Open PowerShell in the project folder and run these commands:

1. Create a virtual environment with `py -m venv .venv`.
2. Activate it with `.\.venv\Scripts\Activate.ps1`.
3. Update pip with `python -m pip install --upgrade pip`.
4. Install project packages with `python -m pip install -r requirements.txt`.

If you want to use a CUDA GPU, install the PyTorch and TorchVision versions that match your CUDA setup, following the official PyTorch installation instructions.

## Train and evaluate

From the project folder, run `python train.py`. By default, the script uses seed 42, batch size 32, five classifier epochs, and five fine-tuning epochs. It uses CUDA if it is available; otherwise, it trains on the CPU. The first run may download pretrained ImageNet weights.

You can change the training settings. For example, run `python train.py --epochs 1 --fine-tune-epochs 1` for a short training run. This can check that training works, but use an appropriate full run for final evaluation.

After training, the `models` folder contains:

- `ham10000_mobilenet_v2.pt`: the best saved model and its training information
- `class_mapping.json`: diagnosis codes, class order, and display names
- `evaluation_metrics.json`: metrics from the held-out test set
- `confusion_matrix.csv`: test predictions grouped by actual and predicted class

The dataset and trained model weights are not included in the repository. Training must be run locally to create the checkpoint and evaluation results.

## Run the web application

Once training has produced the model checkpoint, start the app with `python api.py`. Keep the terminal open and visit `http://127.0.0.1:5000/` in your browser. Select or drag in an image, then choose **Classify Image**.

The prediction API is `POST /predict`. Send an image using a multipart form field named `file`. For example, from PowerShell you can run `curl.exe -X POST -F "file=@lesion.jpg" http://127.0.0.1:5000/predict`.

A successful response includes the predicted class code, its display name, a confidence score, and the research-use disclaimer. The confidence is the model's softmax output; it is not a calibrated probability or medical assessment. Missing or invalid image uploads return an error. If the checkpoint has not been generated, the API reports that it is unavailable.

## Run tests

Run the automated tests with `python -m pytest -q`. They use small generated image fixtures and do not require the full HAM10000 dataset or a download of pretrained weights.

## Main project files

- `api.py` contains the Flask routes and model inference logic.
- `config.py` defines dataset and output paths.
- `ham10000_data.py` loads metadata, finds images, creates lesion-level splits, and provides the dataset class.
- `labels.py` defines the seven diagnosis labels and their display names.
- `models.py` defines the MobileNetV2 classifier.
- `transforms.py` defines image augmentation and evaluation preprocessing.
- `train.py` runs training, fine-tuning, checkpoint saving, and test evaluation.
- `evaluation.py` calculates metrics and writes the confusion matrix.
- `templates\index.html` contains the browser upload and prediction interface.
- `tests` contains the automated API and data-pipeline tests.
- `requirements.txt` lists the Python dependencies.

## Limitations

HAM10000 labels do not represent every skin condition, and the model has not been established as a clinical diagnostic tool. Results may vary with image source, skin tone, acquisition conditions, and class distribution. Test metrics describe only this project's held-out lesion-level split and should not be treated as clinical performance. The Flask server is intended for local development; production use would require appropriate privacy, security, and clinical oversight.
