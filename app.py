"""
Flask REST API for Sound Classification.
Provides endpoints for classifying spectrograms using the trained model.

Usage:
    python app.py
    # Or with Docker: docker compose up
"""

import os
from pathlib import Path

from flask import Flask, request, jsonify, render_template

from predict_sound_category import (
    check_sound, predict as predict_sound, ensure_initialized, PredictionConfig, initialize
)
from logger_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)

app = Flask(__name__)

# Base directory for resolving relative paths
BASE_DIR = Path(__file__).parent.resolve()


# ============================================================================
# Security Helpers
# ============================================================================

def validate_spectrogram_path(path_str: str) -> Path:
    """
    Validate and resolve a spectrogram file path.
    Prevents directory traversal attacks by ensuring the resolved path
    stays within the project directory.

    Args:
        path_str: User-supplied path string

    Returns:
        Resolved Path object

    Raises:
        ValueError: If the path is invalid or outside allowed directories
    """
    resolved = (BASE_DIR / path_str).resolve()

    # Ensure path stays within the project directory
    if not str(resolved).startswith(str(BASE_DIR)):
        raise ValueError("Path traversal detected")

    if not resolved.exists():
        raise FileNotFoundError(f"File not found: {path_str}")

    if not resolved.suffix.lower() == '.png':
        raise ValueError("Only .png spectrogram files are accepted")

    return resolved


# ============================================================================
# Startup
# ============================================================================

@app.before_request
def _initialize_model():
    """Pre-warm the model on the first request."""
    ensure_initialized()
    # Remove this hook after first call so it doesn't run on every request
    app.before_request_funcs[None].remove(_initialize_model)


# ============================================================================
# Routes
# ============================================================================

@app.route('/')
def home():
    """Serve the web prediction interface."""
    return render_template('index.html')


@app.route('/health')
def health():
    """Health check endpoint for load balancers and Docker."""
    return jsonify({"status": "healthy", "model": "v10_efficientnet"})


@app.route('/predict', methods=['POST'])
def predict():
    """Predict from HTML form submission."""
    try:
        form_values = [str(x) for x in request.form.values()]
        if not form_values:
            return render_template('index.html',
                                   prediction_text='Error: No spectrogram path provided')

        spectrogram_path = form_values[0]
        validated_path = validate_spectrogram_path(spectrogram_path)
        output = check_sound(str(validated_path))

        return render_template('index.html',
                               prediction_text=f'Sound prediction - {output}')

    except (ValueError, FileNotFoundError) as e:
        return render_template('index.html',
                               prediction_text=f'Error: {e}')
    except Exception as e:
        logger.error(f"Prediction form error: {e}")
        return render_template('index.html',
                               prediction_text='Error: Classification failed')


@app.route('/predict_api', methods=['POST'])
def predict_api():
    """
    JSON API for sound classification.

    Request:
        POST /predict_api
        Content-Type: application/json
        {"sound": "path/to/spectrogram.png"}

    Response:
        {"category": "siren", "confidence": 0.9996, "is_alarm": false}
    """
    try:
        data = request.get_json(silent=True)
        if not data or 'sound' not in data:
            return jsonify({"error": "Missing 'sound' field in JSON body"}), 400

        spectrogram_path = data['sound']
        validated_path = validate_spectrogram_path(spectrogram_path)

        result = predict_sound(str(validated_path))

        if result is None:
            return jsonify({"error": "Classification failed"}), 500

        return jsonify({
            "category": result.category,
            "confidence": round(result.confidence, 4),
            "is_alarm": result.is_alarm,
            "top_predictions": {k: round(v, 4) for k, v in
                                list(result.all_predictions.items())[:5]},
        })

    except (ValueError, FileNotFoundError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.error(f"API prediction error: {e}")
        return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    debug = os.getenv('FLASK_DEBUG', 'false').lower() in ('true', '1')
    app.run(debug=debug)
