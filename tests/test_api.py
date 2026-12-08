from io import BytesIO

from PIL import Image

from api import DISCLAIMER, create_app


def image_bytes():
    image = Image.new("RGB", (16, 16), color=(120, 90, 80))
    data = BytesIO()
    image.save(data, format="JPEG")
    data.seek(0)
    return data


def test_predict_endpoint_returns_skin_lesion_result_and_disclaimer():
    def predictor(image):
        assert image.mode == "RGB"
        return {
            "class_code": "mel",
            "class_name": "Melanoma",
            "probability": 0.75,
            "disclaimer": DISCLAIMER,
        }

    app = create_app(predictor=predictor)
    app.config["TESTING"] = True

    response = app.test_client().post(
        "/predict",
        data={"file": (image_bytes(), "lesion.jpg")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.json["class_code"] == "mel"
    assert response.json["class_name"] == "Melanoma"
    assert response.json["disclaimer"] == DISCLAIMER


def test_predict_endpoint_rejects_missing_or_invalid_images():
    def predictor(image):
        return {"image_size": image.size}

    client = create_app(predictor=predictor).test_client()

    missing = client.post("/predict", data={})
    invalid = client.post(
        "/predict",
        data={"file": (BytesIO(b"not an image"), "invalid.jpg")},
        content_type="multipart/form-data",
    )

    assert missing.status_code == 400
    assert invalid.status_code == 400


def test_missing_checkpoint_returns_service_unavailable(tmp_path):
    response = create_app(
        checkpoint_path=tmp_path / "missing.pt",
        class_mapping_path=tmp_path / "missing.json",
    ).test_client().post(
        "/predict",
        data={"file": (image_bytes(), "lesion.jpg")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 503
    assert "run train.py first" in response.json["error"]


def test_upload_page_contains_disclaimer_and_skin_lesion_description():
    response = create_app().test_client().get("/")

    assert response.status_code == 200
    assert b"Research and educational use only" in response.data
    assert b"HAM10000 Skin Lesion Classification" in response.data
