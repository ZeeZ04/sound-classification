"""
Transfer Learning Model Architecture for Sound Classification.
Uses pretrained ImageNet backbones (VGG16 or EfficientNetB0) with a custom
classification head for ESC-50 spectrogram classification.

Usage:
    from model_architecture_transfer import get_transfer_model
    model = get_transfer_model(base='vgg16', num_classes=50)
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from typing import Tuple, Optional, Callable

from logger_config import get_logger

logger = get_logger(__name__)


# ============================================================================
# Serializable Preprocessing Layers
# ============================================================================

@tf.keras.utils.register_keras_serializable(package='AudioCapture')
class EfficientNetPreprocessing(layers.Layer):
    """Backbone-specific preprocessing for EfficientNet models.

    Calls tf.keras.applications.efficientnet.preprocess_input internally.
    In TF 2.16+/Keras 3, this is a pass-through since EfficientNet has
    built-in rescaling layers, but we wrap it for correct serialization.

    Replaces Lambda(preprocess_input) which cannot be saved/loaded.
    """

    def call(self, inputs):
        return tf.keras.applications.efficientnet.preprocess_input(inputs)

    def get_config(self):
        return super().get_config()


@tf.keras.utils.register_keras_serializable(package='AudioCapture')
class VGG16Preprocessing(layers.Layer):
    """Backbone-specific preprocessing for VGG16 models.

    Calls tf.keras.applications.vgg16.preprocess_input internally
    (RGB to BGR conversion + ImageNet mean subtraction).

    Replaces Lambda(preprocess_input) which cannot be saved/loaded.
    """

    def call(self, inputs):
        return tf.keras.applications.vgg16.preprocess_input(inputs)

    def get_config(self):
        return super().get_config()


PREPROCESSING_LAYERS = {
    'vgg16': VGG16Preprocessing,
    'efficientnet': EfficientNetPreprocessing,
}


# ============================================================================
# Configuration
# ============================================================================

DEFAULT_INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)
DEFAULT_NUM_CLASSES: int = 50

SUPPORTED_BACKBONES = {
    'vgg16': {
        'app': tf.keras.applications.VGG16,
        'name': 'VGG16',
    },
    'efficientnet': {
        'app': tf.keras.applications.EfficientNetB0,
        'name': 'EfficientNetB0',
    },
}


# ============================================================================
# Model Creation
# ============================================================================

def create_transfer_model(
    base: str = 'vgg16',
    num_classes: int = DEFAULT_NUM_CLASSES,
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
) -> Model:
    """
    Create a transfer learning model with a pretrained backbone.

    The backbone-specific preprocessing is baked into the model as a custom
    layer named 'preprocessing', so inference code can pass raw [0, 255]
    images without needing to know which backbone was used.

    Uses proper Keras Layer subclasses (not Lambda) for reliable
    serialization with the .keras format.

    Args:
        base: Backbone to use ('vgg16' or 'efficientnet')
        num_classes: Number of output classes
        input_shape: Input image shape (H, W, C)

    Returns:
        Uncompiled Keras Functional model
    """
    if base not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone: '{base}'. Choose from: {list(SUPPORTED_BACKBONES.keys())}")

    backbone_config = SUPPORTED_BACKBONES[base]
    backbone_name = backbone_config['name']

    logger.info(f"Creating transfer model with {backbone_name} backbone")

    # Input
    inputs = layers.Input(shape=input_shape, name='input')

    # Bake backbone preprocessing into the model (serializable custom layer)
    preprocessing_cls = PREPROCESSING_LAYERS[base]
    x = preprocessing_cls(name='preprocessing')(inputs)

    # Pretrained backbone (frozen)
    base_model = backbone_config['app'](
        include_top=False,
        weights='imagenet',
        input_shape=input_shape,
    )
    base_model.trainable = False
    base_model._name = f'{base}_base'

    x = base_model(x, training=False)

    # Classification head
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    x = layers.Dense(256, activation='relu', name='dense1')(x)
    x = layers.Dropout(0.5, name='dropout1')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)

    model = Model(inputs=inputs, outputs=outputs, name=f'SoundClassifier_{backbone_name}')

    trainable = sum(layer.count_params() for layer in model.layers if layer.trainable)
    total = model.count_params()
    logger.info(f"Model created: {total:,} total params, {trainable:,} trainable")

    return model


def compile_transfer_model(
    model: Model,
    learning_rate: float = 1e-4,
    metrics: Optional[list] = None,
) -> Model:
    """
    Compile the transfer model.

    Args:
        model: Keras model to compile
        learning_rate: Learning rate for Adam optimizer
        metrics: Metrics to track (defaults to ['accuracy'])

    Returns:
        Compiled model
    """
    if metrics is None:
        metrics = ['accuracy']

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=metrics,
    )
    return model


def get_transfer_model(
    base: str = 'vgg16',
    num_classes: int = DEFAULT_NUM_CLASSES,
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    learning_rate: float = 1e-4,
    compile: bool = True,
) -> Model:
    """
    Convenience function to create and optionally compile a transfer model.

    Args:
        base: Backbone to use ('vgg16' or 'efficientnet')
        num_classes: Number of output classes
        input_shape: Input image shape
        learning_rate: Learning rate for optimizer
        compile: Whether to compile the model

    Returns:
        Keras Functional model
    """
    model = create_transfer_model(
        base=base,
        num_classes=num_classes,
        input_shape=input_shape,
    )

    if compile:
        model = compile_transfer_model(model, learning_rate=learning_rate)

    return model


# ============================================================================
# Fine-Tuning
# ============================================================================

def prepare_for_fine_tuning(
    model: Model,
    num_layers_to_unfreeze: int = 20,
    learning_rate: float = 1e-5,
) -> Model:
    """
    Unfreeze the top N layers of the backbone for fine-tuning.

    Call this after initial training with a frozen backbone to squeeze out
    additional accuracy. Use a very low learning rate to avoid destroying
    pretrained features.

    Args:
        model: Trained transfer model
        num_layers_to_unfreeze: Number of backbone layers to unfreeze from the top
        learning_rate: Low learning rate for fine-tuning

    Returns:
        Recompiled model ready for fine-tuning
    """
    # Find the backbone layer (it's a nested model)
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is None:
        raise ValueError("Could not find backbone model layer")

    # Unfreeze top N layers
    base_model.trainable = True
    total_layers = len(base_model.layers)
    for layer in base_model.layers[:max(0, total_layers - num_layers_to_unfreeze)]:
        layer.trainable = False

    unfrozen = sum(1 for l in base_model.layers if l.trainable)
    logger.info(f"Fine-tuning: unfroze {unfrozen}/{total_layers} backbone layers")

    # Recompile with low learning rate
    model = compile_transfer_model(model, learning_rate=learning_rate)

    return model


# ============================================================================
# Info
# ============================================================================

def print_model_info(base: str = 'vgg16'):
    """Print transfer model architecture summary."""
    model = get_transfer_model(base=base, num_classes=50)

    print("=" * 60)
    print(f"Transfer Learning Model ({SUPPORTED_BACKBONES[base]['name']})")
    print("=" * 60)
    model.summary()
    print("=" * 60)


if __name__ == "__main__":
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else 'vgg16'
    print_model_info(base)
