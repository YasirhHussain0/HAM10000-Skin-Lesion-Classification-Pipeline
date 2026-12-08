import json
from pathlib import Path

import torch
from flask import Flask, current_app, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from config import CHECKPOINT_PATH, CLASS_MAPPING_PATH
from labels import CLASS_DISPLAY_NAMES, CLASS_NAMES
from models import MobileNetV2Model
from transforms import eval_data_transform

DISCLAIMER = (
    "Research and educational use only. This prediction is not a medical diagnosis."
)


def load_predictor(
    checkpoint_path: Path = CHECKPOINT_PATH,
    class_mapping_path: Path = CLASS_MAPPING_PATH,
):
    checkpoint_path = Path(checkpoint_path)
    class_mapping_path = Path(class_mapping_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"HAM10000 model checkpoint not found at {checkpoint_path}. "
            "Place the dataset locally and run train.py first."
        )
    if not class_mapping_path.is_file():
        raise FileNotFoundError(
            f"HAM10000 class mapping not found at {class_mapping_path}."
        )

    with class_mapping_path.open(encoding="utf-8") as file:
        class_mapping = json.load(file)
    if tuple(class_mapping) != CLASS_NAMES:
        raise ValueError("Class mapping does not match the expected HAM10000 labels")
    for index, class_code in enumerate(CLASS_NAMES):
        if (
            class_mapping[class_code].get("index") != index
            or class_mapping[class_code].get("display_name")
            != CLASS_DISPLAY_NAMES[class_code]
        ):
            raise ValueError(f"Invalid class mapping entry for {class_code!r}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if tuple(checkpoint.get("class_names", ())) != CLASS_NAMES:
        raise ValueError("Model checkpoint does not contain the HAM10000 class order")

    model = MobileNetV2Model(num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    def predict(image: Image.Image):
        image_tensor = eval_data_transform(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(image_tensor), dim=1)[0]
        predicted_index = int(probabilities.argmax().item())
        class_code = CLASS_NAMES[predicted_index]
        return {
            "class_code": class_code,
            "class_name": CLASS_DISPLAY_NAMES[class_code],
            "probability": round(float(probabilities[predicted_index].item()), 5),
            "disclaimer": DISCLAIMER,
        }

    return predict


def create_app(
    predictor=None,
    checkpoint_path: Path = CHECKPOINT_PATH,
    class_mapping_path: Path = CLASS_MAPPING_PATH,
) -> Flask:
    app = Flask(__name__)
    app.config["PREDICTOR"] = predictor
    app.config["CHECKPOINT_PATH"] = checkpoint_path
    app.config["CLASS_MAPPING_PATH"] = class_mapping_path
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify({"error": "The uploaded image exceeds the 10 MB limit"}), 413

    @app.route("/predict", methods=["POST"])
    def predict_endpoint():
        if "file" not in request.files:
            return jsonify({"error": "No image file was included in the request"}), 400
        uploaded_file = request.files["file"]
        if not uploaded_file.filename:
            return jsonify({"error": "No image file was selected"}), 400

        try:
            with Image.open(uploaded_file.stream) as source_image:
                image = source_image.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            return jsonify({"error": "The uploaded file is not a readable image"}), 400

        predictor_fn = current_app.config.get("PREDICTOR")
        if predictor_fn is None:
            try:
                predictor_fn = load_predictor(
                    current_app.config["CHECKPOINT_PATH"],
                    current_app.config["CLASS_MAPPING_PATH"],
                )
            except FileNotFoundError as error:
                return jsonify({"error": str(error)}), 503
            current_app.config["PREDICTOR"] = predictor_fn

        return jsonify(predictor_fn(image))

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
