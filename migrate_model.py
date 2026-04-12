"""
One-time migration script: converts a Lambda-based transfer model to use
proper serializable preprocessing layers so it can be saved/loaded reliably.

Usage:
    python migrate_model.py models/model_v10_efficientnet_best.keras efficientnet
"""

import sys
import zipfile
import tempfile
import shutil
from pathlib import Path

import tensorflow as tf
from model_architecture_transfer import (
    get_transfer_model,
    prepare_for_fine_tuning,
    EfficientNetPreprocessing,
    VGG16Preprocessing,
)
from logger_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


def migrate_model(old_model_path: str, base: str = 'efficientnet') -> str:
    """
    Migrate a Lambda-based model to use serializable preprocessing layers.

    1. Build a new model with the fixed architecture
    2. Extract weights from the old .keras file
    3. Load those weights into the new model
    4. Save the new model (overwrites the old one with a backup)

    Args:
        old_model_path: Path to the old .keras model
        base: Backbone type ('efficientnet' or 'vgg16')

    Returns:
        Path to the migrated model
    """
    old_path = Path(old_model_path)
    if not old_path.exists():
        raise FileNotFoundError(f"Model not found: {old_model_path}")

    logger.info(f"Migrating model: {old_model_path} (backbone: {base})")

    # Step 1: Build new model with serializable preprocessing layer
    logger.info("Building new model architecture...")
    new_model = get_transfer_model(base=base, num_classes=50, compile=False)

    # Unfreeze all layers to match the fine-tuned model's layer structure
    # (the saved model has unfrozen backbone layers)
    new_model = prepare_for_fine_tuning(new_model, num_layers_to_unfreeze=999, learning_rate=1e-5)

    # Step 2: Extract weights from old .keras file
    # .keras files are zip archives containing config.json and model.weights.h5
    logger.info("Extracting weights from old model...")
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(old_model_path, 'r') as zf:
            zf.extractall(tmpdir)

        weights_path = Path(tmpdir) / 'model.weights.h5'
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Could not find model.weights.h5 in {old_model_path}. "
                "Contents: " + str(list(Path(tmpdir).rglob('*')))
            )

        # Step 3: Load weights into new model
        logger.info("Loading weights into new architecture...")
        new_model.load_weights(str(weights_path))

    # Step 4: Save the fixed model
    backup_path = old_path.with_suffix('.keras.bak')
    shutil.copy2(old_model_path, backup_path)
    logger.info(f"Backed up old model to: {backup_path}")

    new_model.save(str(old_path))
    logger.info(f"Saved migrated model to: {old_path}")

    # Step 5: Verify it loads cleanly
    logger.info("Verifying model loads correctly...")
    loaded = tf.keras.models.load_model(str(old_path), custom_objects={
        'EfficientNetPreprocessing': EfficientNetPreprocessing,
        'VGG16Preprocessing': VGG16Preprocessing,
    })
    logger.info(f"Verification passed. Model input: {loaded.input_shape}, output: {loaded.output_shape}")

    return str(old_path)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python migrate_model.py <model_path> [backbone]")
        print("Example: python migrate_model.py models/model_v10_efficientnet_best.keras efficientnet")
        sys.exit(1)

    model_path = sys.argv[1]
    backbone = sys.argv[2] if len(sys.argv) > 2 else 'efficientnet'

    migrated = migrate_model(model_path, base=backbone)
    print(f"\nMigration complete: {migrated}")
    print("The model can now be saved/loaded without serialization errors.")
