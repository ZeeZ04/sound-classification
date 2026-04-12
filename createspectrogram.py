"""
Spectrogram Generation Module.
Converts audio files to mel spectrogram images for CNN classification.

Usage:
    # As a module
    from createspectrogram import create_spectrogram
    spectrogram_path = create_spectrogram("sounds/audio.wav")
    
    # From command line
    python createspectrogram.py sounds/audio.wav
    python createspectrogram.py sounds/audio.wav --output spectrograms/custom.png
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (required for server/thread use)
import matplotlib.pyplot as plt

from logger_config import setup_logging, get_logger, log_exceptions


# ============================================================================
# Configuration
# ============================================================================

# Default output directory
SPECTROGRAM_DIR = Path("./spectrograms")

# Spectrogram generation parameters
DEFAULT_SR = 22050          # Sample rate for loading
DEFAULT_N_FFT = 2048        # FFT window size
DEFAULT_HOP_LENGTH = 512    # Hop length between frames
DEFAULT_N_MELS = 128        # Number of mel bands
DEFAULT_FMAX = 8000         # Maximum frequency

# Figure settings
FIGURE_DPI = 100
FIGURE_FORMAT = 'png'

# Initialize logging
setup_logging()
logger = get_logger(__name__)


# ============================================================================
# Spectrogram Generation
# ============================================================================

@log_exceptions(reraise=True)
def generate_mel_spectrogram(
    audio_path: str,
    sr: int = DEFAULT_SR,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    n_mels: int = DEFAULT_N_MELS,
    fmax: int = DEFAULT_FMAX
) -> np.ndarray:
    """
    Generate a mel spectrogram from an audio file.
    
    Args:
        audio_path: Path to the audio file
        sr: Target sample rate
        n_fft: FFT window size
        hop_length: Hop length between frames
        n_mels: Number of mel bands
        fmax: Maximum frequency
    
    Returns:
        Log-scaled mel spectrogram as numpy array
    """
    logger.debug(f"Loading audio: {audio_path}")
    
    # Load audio
    y, loaded_sr = librosa.load(audio_path, sr=sr)
    
    logger.debug(f"Audio loaded: {len(y)} samples at {loaded_sr} Hz ({len(y)/loaded_sr:.2f}s)")
    
    # Generate mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=loaded_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=fmax
    )
    
    # Convert to log scale (dB)
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    logger.debug(f"Spectrogram shape: {log_mel_spec.shape}")
    
    return log_mel_spec


@log_exceptions(reraise=True)
def save_spectrogram_image(
    spectrogram: np.ndarray,
    output_path: str,
    sr: int = DEFAULT_SR,
    hop_length: int = DEFAULT_HOP_LENGTH
) -> None:
    """
    Save a spectrogram as an image file.
    
    Creates a clean image suitable for CNN input (no axes, labels, or whitespace).
    
    Args:
        spectrogram: Log-scaled mel spectrogram array
        output_path: Path to save the image
        sr: Sample rate (for display)
        hop_length: Hop length (for display)
    """
    # Create figure with no padding
    fig = plt.figure(frameon=False)
    ax = fig.add_subplot(1, 1, 1)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    
    # Display spectrogram
    librosa.display.specshow(
        spectrogram,
        sr=sr,
        hop_length=hop_length,
        x_axis=None,
        y_axis=None,
        ax=ax
    )
    
    # Remove axes
    ax.axis('off')
    
    # Ensure output directory exists
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Save
    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
        format=FIGURE_FORMAT,
        bbox_inches='tight',
        pad_inches=0
    )
    plt.close(fig)
    
    logger.debug(f"Saved spectrogram: {output_path}")


def create_spectrogram(
    audio_path: str,
    output_path: Optional[str] = None,
    output_dir: Optional[str] = None
) -> str:
    """
    Create a spectrogram image from an audio file.
    
    This is the main interface function. It loads the audio, generates
    a mel spectrogram, and saves it as a PNG image.
    
    Args:
        audio_path: Path to the input audio file
        output_path: Explicit output path (overrides output_dir)
        output_dir: Output directory (uses input filename + .png)
    
    Returns:
        Path to the generated spectrogram image
    
    Raises:
        FileNotFoundError: If audio file doesn't exist
        ValueError: If audio processing fails
    """
    audio_file = Path(audio_path)
    
    # Validate input
    if not audio_file.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    # Determine output path
    if output_path:
        spec_path = Path(output_path)
    else:
        out_dir = Path(output_dir) if output_dir else SPECTROGRAM_DIR
        spec_path = out_dir / f"{audio_file.stem}.png"
    
    logger.info(f"Creating spectrogram: {audio_path} -> {spec_path}")
    
    # Generate spectrogram
    mel_spec = generate_mel_spectrogram(str(audio_file))
    
    # Save image
    save_spectrogram_image(mel_spec, str(spec_path))
    
    logger.info(f"Spectrogram created successfully: {spec_path}")
    
    return str(spec_path)


def create_spectrograms_batch(
    audio_files: list,
    output_dir: Optional[str] = None,
    skip_existing: bool = True
) -> list:
    """
    Create spectrograms for multiple audio files.
    
    Args:
        audio_files: List of audio file paths
        output_dir: Output directory for spectrograms
        skip_existing: Skip files that already have spectrograms
    
    Returns:
        List of created spectrogram paths
    """
    out_dir = Path(output_dir) if output_dir else SPECTROGRAM_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    
    created = []
    
    for i, audio_path in enumerate(audio_files, 1):
        audio_file = Path(audio_path)
        spec_path = out_dir / f"{audio_file.stem}.png"
        
        if skip_existing and spec_path.exists():
            logger.debug(f"Skipping existing: {spec_path}")
            created.append(str(spec_path))
            continue
        
        try:
            result = create_spectrogram(str(audio_file), output_dir=str(out_dir))
            created.append(result)
            
            if i % 10 == 0:
                logger.info(f"Progress: {i}/{len(audio_files)}")
                
        except Exception as e:
            logger.error(f"Failed to process {audio_path}: {e}")
            continue
    
    logger.info(f"Created {len(created)} spectrograms")
    return created


# ============================================================================
# Main
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate mel spectrogram from audio file',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        'audio_file',
        type=str,
        help='Path to input audio file'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output spectrogram path'
    )
    
    parser.add_argument(
        '--output-dir', '-d',
        type=str,
        default=str(SPECTROGRAM_DIR),
        help='Output directory for spectrogram'
    )
    
    return parser.parse_args()


def main():
    """Command-line interface."""
    args = parse_args()
    
    try:
        spec_path = create_spectrogram(
            args.audio_file,
            output_path=args.output,
            output_dir=args.output_dir
        )
        print(f"Created: {spec_path}")
        
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to create spectrogram: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
