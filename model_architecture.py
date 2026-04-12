"""
Model Architecture for Sound Classification CNN.
Single source of truth for the neural network architecture.

This module defines the CNN architecture used for classifying environmental 
sounds from spectrogram images. The model is trained on the ESC-50 dataset.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, 
    Dropout, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from typing import Tuple, Optional


# ============================================================================
# Model Configuration
# ============================================================================

# Default input shape for spectrograms
DEFAULT_INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)

# Default number of classes (ESC-50 has 50 categories)
DEFAULT_NUM_CLASSES: int = 50

# L2 regularization factor
L2_REGULARIZATION: float = 1e-4


def create_sound_classifier(
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    num_classes: int = DEFAULT_NUM_CLASSES,
    dropout_conv: float = 0.25,
    dropout_dense: float = 0.5,
    use_batch_norm: bool = True,
    l2_reg: float = L2_REGULARIZATION
) -> Sequential:
    """
    Create the CNN model for sound classification.
    
    Architecture:
        - 4 Convolutional blocks (Conv2D + BatchNorm + MaxPool + Dropout)
        - 2 Dense layers with dropout
        - Softmax output layer
    
    Args:
        input_shape: Shape of input spectrograms (height, width, channels)
        num_classes: Number of output classes
        dropout_conv: Dropout rate after convolutional layers
        dropout_dense: Dropout rate after dense layers
        use_batch_norm: Whether to use batch normalization
        l2_reg: L2 regularization factor for kernel weights
    
    Returns:
        Compiled Keras Sequential model
    
    Example:
        >>> model = create_sound_classifier(num_classes=50)
        >>> model.summary()
    """
    model = Sequential(name="SoundClassifier")
    
    # Input layer (explicit for clarity)
    model.add(Input(shape=input_shape))
    
    # ========== Convolutional Block 1 ==========
    model.add(Conv2D(
        filters=32, 
        kernel_size=(3, 3), 
        activation='relu',
        padding='same',
        kernel_regularizer=l2(l2_reg),
        name='conv1'
    ))
    if use_batch_norm:
        model.add(BatchNormalization(name='bn1'))
    model.add(MaxPooling2D(pool_size=(2, 2), name='pool1'))
    model.add(Dropout(dropout_conv, name='dropout1'))
    
    # ========== Convolutional Block 2 ==========
    model.add(Conv2D(
        filters=64, 
        kernel_size=(3, 3), 
        activation='relu',
        padding='same',
        kernel_regularizer=l2(l2_reg),
        name='conv2'
    ))
    if use_batch_norm:
        model.add(BatchNormalization(name='bn2'))
    model.add(MaxPooling2D(pool_size=(2, 2), name='pool2'))
    model.add(Dropout(dropout_conv, name='dropout2'))
    
    # ========== Convolutional Block 3 ==========
    model.add(Conv2D(
        filters=128, 
        kernel_size=(3, 3), 
        activation='relu',
        padding='same',
        kernel_regularizer=l2(l2_reg),
        name='conv3'
    ))
    if use_batch_norm:
        model.add(BatchNormalization(name='bn3'))
    model.add(MaxPooling2D(pool_size=(2, 2), name='pool3'))
    model.add(Dropout(dropout_conv, name='dropout3'))
    
    # ========== Convolutional Block 4 ==========
    model.add(Conv2D(
        filters=128, 
        kernel_size=(3, 3), 
        activation='relu',
        padding='same',
        kernel_regularizer=l2(l2_reg),
        name='conv4'
    ))
    if use_batch_norm:
        model.add(BatchNormalization(name='bn4'))
    model.add(MaxPooling2D(pool_size=(2, 2), name='pool4'))
    model.add(Dropout(dropout_conv, name='dropout4'))
    
    # ========== Flatten ==========
    model.add(Flatten(name='flatten'))
    
    # ========== Dense Block 1 ==========
    model.add(Dense(
        units=256, 
        activation='relu',
        kernel_regularizer=l2(l2_reg),
        name='dense1'
    ))
    if use_batch_norm:
        model.add(BatchNormalization(name='bn_dense1'))
    model.add(Dropout(dropout_dense, name='dropout_dense1'))
    
    # ========== Dense Block 2 ==========
    model.add(Dense(
        units=128, 
        activation='relu',
        kernel_regularizer=l2(l2_reg),
        name='dense2'
    ))
    model.add(Dropout(dropout_dense * 0.6, name='dropout_dense2'))  # 0.3 dropout
    
    # ========== Output Layer ==========
    model.add(Dense(
        units=num_classes, 
        activation='softmax',
        name='output'
    ))
    
    return model


def compile_model(
    model: Sequential,
    learning_rate: float = 0.001,
    metrics: Optional[list] = None
) -> Sequential:
    """
    Compile the model with optimizer and loss function.
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for Adam optimizer
        metrics: List of metrics to track (defaults to ['accuracy'])
    
    Returns:
        Compiled model
    """
    if metrics is None:
        metrics = ['accuracy']
    
    optimizer = Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=metrics
    )
    
    return model


def get_model(
    num_classes: int = DEFAULT_NUM_CLASSES,
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    learning_rate: float = 0.001,
    compile: bool = True
) -> Sequential:
    """
    Convenience function to create and optionally compile the model.
    
    Args:
        num_classes: Number of output classes
        input_shape: Shape of input spectrograms
        learning_rate: Learning rate for optimizer
        compile: Whether to compile the model
    
    Returns:
        Keras Sequential model
    """
    model = create_sound_classifier(
        input_shape=input_shape,
        num_classes=num_classes
    )
    
    if compile:
        model = compile_model(model, learning_rate=learning_rate)
    
    return model


# ============================================================================
# Model Information
# ============================================================================

def print_model_info():
    """Print model architecture summary and parameter count."""
    model = get_model(num_classes=50)
    
    print("=" * 60)
    print("Sound Classification CNN Architecture")
    print("=" * 60)
    model.summary()
    
    total_params = model.count_params()
    trainable_params = sum([
        layer.count_params() for layer in model.layers if layer.trainable
    ])
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("=" * 60)


if __name__ == "__main__":
    print_model_info()
