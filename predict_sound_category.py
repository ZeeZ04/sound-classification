"""
Sound Classification Prediction Module.
Loads trained model and classifies spectrograms into sound categories.

Usage:
    # As a module
    from predict_sound_category import check_sound, initialize
    initialize()
    result = check_sound("spectrograms/sound_001.png")
    
    # From command line
    python predict_sound_category.py spectrograms/sound_001.png
"""

import os
import sys
import time
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.models import load_model

from logger_config import (
    setup_logging, get_logger, log_detection, 
    log_exceptions, log_audio_event
)
from sendmail import send_alert


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class PredictionConfig:
    """Configuration for the prediction system."""
    model_path: str = "models/model_v10_efficientnet_best.keras"
    labels_path: str = "mylabels.txt"
    alarm_categories_path: str = "alarm_categories.txt"
    input_size: Tuple[int, int, int] = (224, 224, 3)
    confidence_threshold: float = 0.3  # Minimum confidence to report
    max_retries: int = 5
    retry_delay: float = 1.0


# Default config
CONFIG = PredictionConfig()

# Module state
_model: Optional[tf.keras.Model] = None
_labels: Optional[Dict[int, str]] = None
_alarm_categories: List[str] = []
_initialized: bool = False
_has_preprocessing_layer: bool = False

# Initialize logging
setup_logging()
logger = get_logger(__name__)


# ============================================================================
# Initialization
# ============================================================================

@log_exceptions(reraise=True)
def load_model_file(model_path: str) -> tf.keras.Model:
    """
    Load the trained Keras model.
    
    Args:
        model_path: Path to the .keras model file
    
    Returns:
        Loaded Keras model
    
    Raises:
        FileNotFoundError: If model file doesn't exist
        ValueError: If model fails to load
    """
    model_file = Path(model_path)
    
    if not model_file.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Train a model first using: python train_model.py model_v5"
        )
    
    logger.info(f"Loading model from: {model_path}")
    
    try:
        # Import custom layers so Keras can deserialize transfer learning models
        from model_architecture_transfer import EfficientNetPreprocessing, VGG16Preprocessing
        model = load_model(model_path, custom_objects={
            'EfficientNetPreprocessing': EfficientNetPreprocessing,
            'VGG16Preprocessing': VGG16Preprocessing,
        })
        logger.info(f"Model loaded successfully. Input shape: {model.input_shape}")
        return model
    except Exception as e:
        raise ValueError(f"Failed to load model: {e}")


@log_exceptions(reraise=True)
def load_labels_file(labels_path: str) -> Dict[int, str]:
    """
    Load category labels from pickle file.
    
    Args:
        labels_path: Path to the labels pickle file
    
    Returns:
        Dictionary mapping category codes to names
    """
    labels_file = Path(labels_path)
    
    if not labels_file.exists():
        raise FileNotFoundError(
            f"Labels file not found: {labels_path}\n"
            "Run prepare_data.py first to generate labels."
        )
    
    with open(labels_file, "rb") as f:
        labels = pickle.load(f)
    
    logger.info(f"Loaded {len(labels)} category labels")
    return labels


@log_exceptions(reraise=True)
def load_alarm_categories(alarm_path: str) -> List[str]:
    """
    Load alarm category names from text file.
    
    Args:
        alarm_path: Path to alarm categories file
    
    Returns:
        List of category names that trigger alarms
    """
    alarm_file = Path(alarm_path)
    
    if not alarm_file.exists():
        logger.warning(f"Alarm categories file not found: {alarm_path}")
        logger.warning("No alarm categories will be configured")
        return []
    
    with open(alarm_file, 'r') as f:
        categories = [line.strip() for line in f if line.strip()]
    
    logger.info(f"Loaded {len(categories)} alarm categories: {categories}")
    return categories


def initialize(config: Optional[PredictionConfig] = None) -> None:
    """
    Initialize the prediction system.
    
    Loads the model, labels, and alarm categories. Must be called before
    making predictions.
    
    Args:
        config: Optional configuration override
    """
    global _model, _labels, _alarm_categories, _initialized, _has_preprocessing_layer, CONFIG
    
    if _initialized:
        logger.debug("Prediction system already initialized")
        return
    
    if config:
        CONFIG = config
    
    logger.info("Initializing prediction system...")
    
    # Load model
    _model = load_model_file(CONFIG.model_path)

    # Detect if model has baked-in preprocessing (transfer learning models)
    _has_preprocessing_layer = any(layer.name == 'preprocessing' for layer in _model.layers)
    if _has_preprocessing_layer:
        logger.info("Detected transfer learning model (has preprocessing layer)")
    else:
        logger.info("Detected custom model (will apply manual normalization)")

    # Load labels
    _labels = load_labels_file(CONFIG.labels_path)
    
    # Load alarm categories
    _alarm_categories = load_alarm_categories(CONFIG.alarm_categories_path)
    
    _initialized = True
    logger.info("Prediction system initialized successfully")


def ensure_initialized() -> None:
    """Ensure the system is initialized, initializing if needed."""
    if not _initialized:
        initialize()


# ============================================================================
# Prediction
# ============================================================================

@log_exceptions(reraise=False)
def load_spectrogram(
    spectrogram_path: str,
    target_size: Tuple[int, int, int] = (224, 224, 3),
    max_retries: int = 5,
    retry_delay: float = 1.0
) -> Optional[np.ndarray]:
    """
    Load and preprocess a spectrogram image.
    
    Includes retry logic to handle cases where the file is still being written.
    
    Args:
        spectrogram_path: Path to the spectrogram PNG file
        target_size: Target image dimensions
        max_retries: Maximum number of load attempts
        retry_delay: Seconds to wait between retries
    
    Returns:
        Preprocessed numpy array ready for model input, or None on failure
    """
    spec_file = Path(spectrogram_path)
    
    if not spec_file.exists():
        logger.error(f"Spectrogram file not found: {spectrogram_path}")
        return None
    
    # Retry loop to handle file being written
    for attempt in range(max_retries):
        try:
            # First verify the file is readable with PIL
            with Image.open(spectrogram_path) as img:
                img.verify()
            
            # Now load with Keras
            img = keras_image.load_img(spectrogram_path, target_size=target_size[:2])
            img_array = keras_image.img_to_array(img)
            
            # Normalize (skip for transfer models — preprocessing is baked in)
            if not _has_preprocessing_layer:
                img_array = img_array / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            return img_array
            
        except Exception as e:
            if attempt < max_retries - 1:
                logger.warning(f"Failed to load spectrogram (attempt {attempt + 1}): {e}")
                time.sleep(retry_delay)
            else:
                logger.error(f"Failed to load spectrogram after {max_retries} attempts: {e}")
                return None
    
    return None


def is_alarm_category(category: str) -> bool:
    """Check if a category should trigger an alarm."""
    return category.lower() in [c.lower() for c in _alarm_categories]


@dataclass
class PredictionResult:
    """Result of a sound classification prediction."""
    category: str
    confidence: float
    is_alarm: bool
    all_predictions: Dict[str, float]
    spectrogram_path: str


@log_exceptions(reraise=False)
def predict(spectrogram_path: str) -> Optional[PredictionResult]:
    """
    Classify a spectrogram image.
    
    Args:
        spectrogram_path: Path to the spectrogram PNG file
    
    Returns:
        PredictionResult with classification details, or None on failure
    """
    ensure_initialized()
    
    logger.debug(f"Classifying: {spectrogram_path}")
    
    # Load spectrogram
    img_array = load_spectrogram(
        spectrogram_path,
        target_size=CONFIG.input_size,
        max_retries=CONFIG.max_retries,
        retry_delay=CONFIG.retry_delay
    )
    
    if img_array is None:
        return None
    
    # Run prediction
    try:
        predictions = _model.predict(img_array, verbose=0)
    except Exception as e:
        logger.error(f"Model prediction failed: {e}")
        return None
    
    # Get top prediction
    pred_probs = predictions[0]
    top_index = int(np.argmax(pred_probs))
    top_confidence = float(pred_probs[top_index])
    top_category = _labels.get(top_index, f"unknown_{top_index}")
    
    # Build all predictions dict (only above threshold)
    all_preds = {}
    for idx, prob in enumerate(pred_probs):
        if prob >= CONFIG.confidence_threshold:
            category_name = _labels.get(idx, f"unknown_{idx}")
            all_preds[category_name] = float(prob)
    
    # Sort by confidence
    all_preds = dict(sorted(all_preds.items(), key=lambda x: x[1], reverse=True))
    
    # Check if alarm
    is_alarm = is_alarm_category(top_category)
    
    result = PredictionResult(
        category=top_category,
        confidence=top_confidence,
        is_alarm=is_alarm,
        all_predictions=all_preds,
        spectrogram_path=spectrogram_path
    )
    
    # Log the detection
    log_detection(
        sound_category=top_category,
        confidence=top_confidence,
        is_alarm=is_alarm,
        audio_file=spectrogram_path
    )
    
    # Send alert if alarm category
    if is_alarm:
        send_alert(
            sound_category=top_category,
            confidence=top_confidence,
            audio_file=spectrogram_path
        )
    
    return result


def check_sound(spectrogram_path: str) -> str:
    """
    Classify a sound and return a formatted result string.
    
    This is the main interface for the audio capture system.
    Maintains backward compatibility with the original API.
    
    Args:
        spectrogram_path: Path to the spectrogram PNG file
    
    Returns:
        Formatted string with category and alarm status
    """
    result = predict(spectrogram_path)
    
    if result is None:
        return "error - classification failed"
    
    # Format result string (maintaining original format for compatibility)
    alarm_text = f"ALARM triggered for {result.category}" if result.is_alarm else "not an alarm category"
    
    # Log detailed info
    logger.info(f"Detected: {result.category} (confidence: {result.confidence:.2%})")
    if result.is_alarm:
        logger.warning(f"🚨 ALARM: {result.category} detected!")
    
    # Log top 3 predictions
    top_3 = list(result.all_predictions.items())[:3]
    logger.debug(f"Top predictions: {top_3}")
    
    return f"{result.category} ({result.confidence:.1%}) - {alarm_text}"


def get_top_predictions(spectrogram_path: str, top_k: int = 5) -> List[Tuple[str, float]]:
    """
    Get the top K predictions for a spectrogram.
    
    Args:
        spectrogram_path: Path to the spectrogram PNG file
        top_k: Number of top predictions to return
    
    Returns:
        List of (category, confidence) tuples
    """
    result = predict(spectrogram_path)
    
    if result is None:
        return []
    
    return list(result.all_predictions.items())[:top_k]


# ============================================================================
# Main
# ============================================================================

def main():
    """Command-line interface for testing classification."""
    if len(sys.argv) < 2:
        print("Usage: python predict_sound_category.py <spectrogram_path>")
        print("Example: python predict_sound_category.py spectrograms/sound_001.png")
        sys.exit(1)
    
    spectrogram_path = sys.argv[1]
    
    # Initialize
    initialize()
    
    # Classify
    result = check_sound(spectrogram_path)
    print(f"\nResult: {result}")
    
    # Show top predictions
    print("\nTop 5 predictions:")
    for category, confidence in get_top_predictions(spectrogram_path, top_k=5):
        print(f"  {category}: {confidence:.2%}")


if __name__ == "__main__":
    main()
