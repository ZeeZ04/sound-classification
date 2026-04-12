"""
Tests for the prediction pipeline and Flask API.

Run with: pytest tests/ -v
"""

import json
import pytest
from pathlib import Path

# Project root (one level up from tests/)
PROJECT_ROOT = Path(__file__).parent.parent


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def predictor():
    """Initialize the prediction system once for all tests in this module."""
    from predict_sound_category import PredictionConfig, initialize, _initialized

    if not _initialized:
        config = PredictionConfig(
            model_path=str(PROJECT_ROOT / "models" / "model_v10_efficientnet_best.keras"),
            labels_path=str(PROJECT_ROOT / "mylabels.txt"),
            alarm_categories_path=str(PROJECT_ROOT / "alarm_categories.txt"),
        )
        initialize(config)

    from predict_sound_category import predict, check_sound, get_top_predictions, _model, _labels
    return {
        "predict": predict,
        "check_sound": check_sound,
        "get_top_predictions": get_top_predictions,
        "model": _model,
        "labels": _labels,
    }


@pytest.fixture(scope="module")
def flask_client():
    """Create a Flask test client."""
    import os
    os.chdir(str(PROJECT_ROOT))
    from app import app
    app.config["TESTING"] = True
    with app.test_client() as client:
        # Trigger model loading
        client.get("/health")
        yield client


def spectrogram_path(category: str) -> str:
    """Get path to a real spectrogram for a given category."""
    spec_dir = PROJECT_ROOT / "ESC-50-master" / "spectrograms" / category
    if spec_dir.exists():
        pngs = list(spec_dir.glob("*.png"))
        if pngs:
            return str(pngs[0])
    return None


# ============================================================================
# Model Loading Tests
# ============================================================================

class TestModelLoading:

    def test_model_loads(self, predictor):
        """Model should be loaded and ready."""
        assert predictor["model"] is not None

    def test_model_input_shape(self, predictor):
        """Model should expect 224x224x3 input."""
        expected = (None, 224, 224, 3)
        assert predictor["model"].input_shape == expected

    def test_model_output_shape(self, predictor):
        """Model should output 50 classes."""
        expected = (None, 50)
        assert predictor["model"].output_shape == expected

    def test_labels_loaded(self, predictor):
        """Should have 50 category labels."""
        assert len(predictor["labels"]) == 50

    def test_has_preprocessing_layer(self, predictor):
        """Transfer model should have a preprocessing layer."""
        layer_names = [l.name for l in predictor["model"].layers]
        assert "preprocessing" in layer_names


# ============================================================================
# Prediction Tests
# ============================================================================

class TestPrediction:

    @pytest.mark.parametrize("category", [
        "siren", "dog", "helicopter", "car_horn", "chainsaw", "clapping",
    ])
    def test_correct_classification(self, predictor, category):
        """Model should correctly classify known spectrograms."""
        path = spectrogram_path(category)
        if path is None:
            pytest.skip(f"No spectrogram found for {category}")

        result = predictor["predict"](path)
        assert result is not None
        assert result.category == category, (
            f"Expected {category}, got {result.category} "
            f"(confidence: {result.confidence:.2%})"
        )

    def test_confidence_above_threshold(self, predictor):
        """Siren prediction should have high confidence."""
        path = spectrogram_path("siren")
        if path is None:
            pytest.skip("No siren spectrogram found")

        result = predictor["predict"](path)
        assert result.confidence > 0.9

    def test_nonexistent_file_returns_none(self, predictor):
        """Missing file should return None, not crash."""
        result = predictor["predict"]("nonexistent_file.png")
        assert result is None

    def test_top_predictions_count(self, predictor):
        """get_top_predictions should return up to k results."""
        path = spectrogram_path("siren")
        if path is None:
            pytest.skip("No siren spectrogram found")

        top = predictor["get_top_predictions"](path, top_k=3)
        assert len(top) <= 3
        assert len(top) >= 1

    def test_alarm_detection(self, predictor):
        """Dog should trigger alarm (it's in alarm_categories.txt)."""
        path = spectrogram_path("dog")
        if path is None:
            pytest.skip("No dog spectrogram found")

        result = predictor["predict"](path)
        assert result is not None
        if result.category == "dog":
            assert result.is_alarm is True


# ============================================================================
# Flask API Tests
# ============================================================================

class TestFlaskAPI:

    def test_home_page(self, flask_client):
        """Home page should return 200."""
        resp = flask_client.get("/")
        assert resp.status_code == 200

    def test_health_check(self, flask_client):
        """Health endpoint should return model info."""
        resp = flask_client.get("/health")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "healthy"

    def test_predict_api_valid(self, flask_client):
        """Valid prediction should return structured JSON."""
        path = spectrogram_path("siren")
        if path is None:
            pytest.skip("No siren spectrogram found")

        # Use relative path from project root
        rel_path = str(Path(path).relative_to(PROJECT_ROOT))
        resp = flask_client.post("/predict_api",
                                 data=json.dumps({"sound": rel_path}),
                                 content_type="application/json")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "category" in data
        assert "confidence" in data
        assert "is_alarm" in data
        assert isinstance(data["confidence"], float)

    def test_predict_api_missing_field(self, flask_client):
        """Missing sound field should return 400."""
        resp = flask_client.post("/predict_api",
                                 data=json.dumps({"wrong": "field"}),
                                 content_type="application/json")
        assert resp.status_code == 400

    def test_predict_api_path_traversal(self, flask_client):
        """Path traversal should be blocked."""
        resp = flask_client.post("/predict_api",
                                 data=json.dumps({"sound": "../../../etc/passwd"}),
                                 content_type="application/json")
        assert resp.status_code == 400
        assert "traversal" in resp.get_json()["error"].lower()

    def test_predict_api_nonexistent_file(self, flask_client):
        """Non-existent file should return 400."""
        resp = flask_client.post("/predict_api",
                                 data=json.dumps({"sound": "nonexistent.png"}),
                                 content_type="application/json")
        assert resp.status_code == 400

    def test_predict_api_non_png(self, flask_client):
        """Non-PNG file should be rejected."""
        resp = flask_client.post("/predict_api",
                                 data=json.dumps({"sound": "requirements.txt"}),
                                 content_type="application/json")
        assert resp.status_code == 400
