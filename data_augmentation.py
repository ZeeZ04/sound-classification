"""
Data Augmentation for Sound Classification Training.
SpecAugment-style augmentation using tf.keras layers for spectrogram images.

Applied only during training (layers are no-ops at inference time).

Usage:
    from data_augmentation import get_augmentation_model
    augment = get_augmentation_model()
    X_train_aug = augment(X_train, training=True)
"""

import tensorflow as tf
from tensorflow.keras import layers, Sequential

from logger_config import get_logger

logger = get_logger(__name__)


# ============================================================================
# Custom SpecAugment Layers
# ============================================================================

class TimeMasking(layers.Layer):
    """Zero out random vertical strips (time axis) of a spectrogram image.

    This simulates missing temporal information, forcing the model to be
    robust to partial occlusion in the time domain.

    Args:
        max_mask_width: Maximum width of mask as fraction of image width (0-1)
        num_masks: Number of masks to apply
    """

    def __init__(self, max_mask_width: float = 0.1, num_masks: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.max_mask_width = max_mask_width
        self.num_masks = num_masks

    def call(self, inputs, training=None):
        if not training:
            return inputs

        shape = tf.shape(inputs)
        height = shape[1]
        width = shape[2]
        channels = shape[3]

        mask = tf.ones_like(inputs)
        max_w = tf.cast(tf.cast(width, tf.float32) * self.max_mask_width, tf.int32)
        max_w = tf.maximum(max_w, 1)

        for _ in range(self.num_masks):
            w = tf.random.uniform([], 1, max_w + 1, dtype=tf.int32)
            start = tf.random.uniform([], 0, width - w + 1, dtype=tf.int32)
            # Create a mask that zeros out columns [start, start+w)
            indices = tf.range(width)
            col_mask = tf.cast(
                tf.logical_or(indices < start, indices >= start + w),
                inputs.dtype,
            )
            col_mask = tf.reshape(col_mask, [1, 1, width, 1])
            col_mask = tf.broadcast_to(col_mask, tf.shape(inputs))
            mask = mask * col_mask

        return inputs * mask

    def get_config(self):
        config = super().get_config()
        config.update({
            'max_mask_width': self.max_mask_width,
            'num_masks': self.num_masks,
        })
        return config


class FrequencyMasking(layers.Layer):
    """Zero out random horizontal strips (frequency axis) of a spectrogram image.

    This simulates missing frequency bands, forcing the model to rely on
    a broader range of spectral features.

    Args:
        max_mask_height: Maximum height of mask as fraction of image height (0-1)
        num_masks: Number of masks to apply
    """

    def __init__(self, max_mask_height: float = 0.1, num_masks: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.max_mask_height = max_mask_height
        self.num_masks = num_masks

    def call(self, inputs, training=None):
        if not training:
            return inputs

        shape = tf.shape(inputs)
        height = shape[1]

        mask = tf.ones_like(inputs)
        max_h = tf.cast(tf.cast(height, tf.float32) * self.max_mask_height, tf.int32)
        max_h = tf.maximum(max_h, 1)

        for _ in range(self.num_masks):
            h = tf.random.uniform([], 1, max_h + 1, dtype=tf.int32)
            start = tf.random.uniform([], 0, height - h + 1, dtype=tf.int32)
            indices = tf.range(height)
            row_mask = tf.cast(
                tf.logical_or(indices < start, indices >= start + h),
                inputs.dtype,
            )
            row_mask = tf.reshape(row_mask, [1, height, 1, 1])
            row_mask = tf.broadcast_to(row_mask, tf.shape(inputs))
            mask = mask * row_mask

        return inputs * mask

    def get_config(self):
        config = super().get_config()
        config.update({
            'max_mask_height': self.max_mask_height,
            'num_masks': self.num_masks,
        })
        return config


# ============================================================================
# Augmentation Pipeline
# ============================================================================

def get_augmentation_model(include_specaugment: bool = True) -> Sequential:
    """
    Create a data augmentation pipeline for spectrogram images.

    All layers are no-ops during inference (training=False).

    Args:
        include_specaugment: Whether to include time/frequency masking

    Returns:
        Sequential model of augmentation layers
    """
    aug_layers = [
        layers.RandomFlip('horizontal', name='aug_flip'),
        layers.RandomRotation(0.014, name='aug_rotate'),  # ~5 degrees
        layers.RandomZoom((-0.1, 0.1), name='aug_zoom'),
        layers.RandomContrast(0.2, name='aug_contrast'),
    ]

    if include_specaugment:
        aug_layers.extend([
            TimeMasking(max_mask_width=0.1, num_masks=2, name='aug_time_mask'),
            FrequencyMasking(max_mask_height=0.1, num_masks=2, name='aug_freq_mask'),
        ])

    model = Sequential(aug_layers, name='data_augmentation')

    layer_names = [l.name for l in aug_layers]
    logger.info(f"Augmentation pipeline created: {layer_names}")

    return model
