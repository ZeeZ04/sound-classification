"""
Audio Resampling Module.
Standardizes audio files to a consistent format for spectrogram generation.

Usage:
    # As a module
    from resampleaudio import resample_audio
    resampled_path = resample_audio("sounds/audio.wav")
    
    # From command line
    python resampleaudio.py sounds/audio.wav
    python resampleaudio.py sounds/audio.wav --duration 5 --sample-rate 22050
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import librosa
import soundfile as sf

from logger_config import setup_logging, get_logger, log_exceptions, log_audio_event


# ============================================================================
# Configuration
# ============================================================================

# Default output directory
RESAMPLED_DIR = Path("./re-sampled-audio")

# Audio processing parameters
DEFAULT_SAMPLE_RATE = 22050     # Target sample rate in Hz
DEFAULT_DURATION = 5.0          # Target duration in seconds

# Initialize logging
setup_logging()
logger = get_logger(__name__)


# ============================================================================
# Audio Processing
# ============================================================================

@log_exceptions(reraise=True)
def load_audio(
    audio_path: str,
    sr: Optional[int] = None
) -> Tuple[np.ndarray, int]:
    """
    Load an audio file.
    
    Args:
        audio_path: Path to the audio file
        sr: Target sample rate (None = preserve original)
    
    Returns:
        Tuple of (audio signal, sample rate)
    """
    audio_file = Path(audio_path)
    
    if not audio_file.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    logger.debug(f"Loading audio: {audio_path}")
    
    y, loaded_sr = librosa.load(audio_path, sr=sr)
    
    logger.debug(f"Loaded: {len(y)} samples at {loaded_sr} Hz ({len(y)/loaded_sr:.2f}s)")
    
    return y, loaded_sr


def pad_or_trim_audio(
    audio: np.ndarray,
    target_samples: int
) -> np.ndarray:
    """
    Pad or trim audio to a target length.
    
    Args:
        audio: Audio signal array
        target_samples: Target number of samples
    
    Returns:
        Audio array with exactly target_samples length
    """
    current_samples = len(audio)
    
    if current_samples < target_samples:
        # Pad with zeros
        padding = target_samples - current_samples
        audio = np.pad(audio, (0, padding), mode='constant', constant_values=0)
        logger.debug(f"Padded audio: {current_samples} -> {target_samples} samples")
    elif current_samples > target_samples:
        # Trim
        audio = audio[:target_samples]
        logger.debug(f"Trimmed audio: {current_samples} -> {target_samples} samples")
    
    return audio


@log_exceptions(reraise=True)
def save_audio(
    audio: np.ndarray,
    output_path: str,
    sample_rate: int
) -> None:
    """
    Save audio to a file.
    
    Args:
        audio: Audio signal array
        output_path: Path to save the file
        sample_rate: Sample rate in Hz
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    sf.write(output_path, audio, sample_rate)
    
    logger.debug(f"Saved audio: {output_path}")


def resample_audio(
    audio_path: str,
    output_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    target_duration: float = DEFAULT_DURATION
) -> str:
    """
    Resample and standardize an audio file.
    
    Converts the audio to a consistent sample rate and duration suitable
    for spectrogram generation.
    
    Args:
        audio_path: Path to input audio file
        output_path: Explicit output path (overrides output_dir)
        output_dir: Output directory (uses input filename)
        target_sr: Target sample rate in Hz
        target_duration: Target duration in seconds
    
    Returns:
        Path to the resampled audio file
    
    Raises:
        FileNotFoundError: If input file doesn't exist
        ValueError: If audio processing fails
    """
    audio_file = Path(audio_path)
    
    if not audio_file.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    # Determine output path
    if output_path:
        out_path = Path(output_path)
    else:
        out_dir = Path(output_dir) if output_dir else RESAMPLED_DIR
        out_path = out_dir / audio_file.name
    
    log_audio_event(
        "resample",
        f"Processing audio",
        input=str(audio_file),
        target_sr=target_sr,
        target_duration=target_duration
    )
    
    # Load audio (resampling to target rate)
    audio, sr = load_audio(str(audio_file), sr=target_sr)
    
    # Calculate target samples
    target_samples = int(target_duration * target_sr)
    
    # Pad or trim
    audio = pad_or_trim_audio(audio, target_samples)
    
    # Save
    save_audio(audio, str(out_path), target_sr)
    
    log_audio_event(
        "resample",
        f"Completed",
        output=str(out_path),
        duration=target_duration
    )
    
    return str(out_path)


def resample_batch(
    audio_files: list,
    output_dir: Optional[str] = None,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    target_duration: float = DEFAULT_DURATION,
    skip_existing: bool = True
) -> list:
    """
    Resample multiple audio files.
    
    Args:
        audio_files: List of audio file paths
        output_dir: Output directory for resampled files
        target_sr: Target sample rate
        target_duration: Target duration
        skip_existing: Skip files that already exist
    
    Returns:
        List of output file paths
    """
    out_dir = Path(output_dir) if output_dir else RESAMPLED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    
    processed = []
    
    for i, audio_path in enumerate(audio_files, 1):
        audio_file = Path(audio_path)
        out_path = out_dir / audio_file.name
        
        if skip_existing and out_path.exists():
            logger.debug(f"Skipping existing: {out_path}")
            processed.append(str(out_path))
            continue
        
        try:
            result = resample_audio(
                str(audio_file),
                output_dir=str(out_dir),
                target_sr=target_sr,
                target_duration=target_duration
            )
            processed.append(result)
            
            if i % 10 == 0:
                logger.info(f"Progress: {i}/{len(audio_files)}")
                
        except Exception as e:
            logger.error(f"Failed to process {audio_path}: {e}")
            continue
    
    logger.info(f"Processed {len(processed)} audio files")
    return processed


# ============================================================================
# Audio Info Utilities
# ============================================================================

def get_audio_info(audio_path: str) -> dict:
    """
    Get information about an audio file.
    
    Args:
        audio_path: Path to the audio file
    
    Returns:
        Dictionary with audio properties
    """
    y, sr = load_audio(audio_path, sr=None)
    
    return {
        'path': audio_path,
        'sample_rate': sr,
        'samples': len(y),
        'duration': len(y) / sr,
        'channels': 1 if y.ndim == 1 else y.shape[0],
        'dtype': str(y.dtype)
    }


# ============================================================================
# Main
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Resample audio file to standard format',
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
        help='Output file path'
    )
    
    parser.add_argument(
        '--output-dir', '-d',
        type=str,
        default=str(RESAMPLED_DIR),
        help='Output directory'
    )
    
    parser.add_argument(
        '--sample-rate', '-sr',
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help='Target sample rate in Hz'
    )
    
    parser.add_argument(
        '--duration', '-t',
        type=float,
        default=DEFAULT_DURATION,
        help='Target duration in seconds'
    )
    
    parser.add_argument(
        '--info',
        action='store_true',
        help='Show audio file info instead of resampling'
    )
    
    return parser.parse_args()


def main():
    """Command-line interface."""
    args = parse_args()
    
    try:
        if args.info:
            # Show audio info
            info = get_audio_info(args.audio_file)
            print("\nAudio File Info:")
            for key, value in info.items():
                print(f"  {key}: {value}")
        else:
            # Resample
            output = resample_audio(
                args.audio_file,
                output_path=args.output,
                output_dir=args.output_dir,
                target_sr=args.sample_rate,
                target_duration=args.duration
            )
            print(f"Resampled: {output}")
            
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to process audio: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
