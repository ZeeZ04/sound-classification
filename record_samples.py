"""
Custom Audio Recording for Sound Classification.
Records audio clips via microphone and processes them through the
resample → spectrogram pipeline.

Useful for adding more samples to weak classes (engine, pig, water_drops)
or recording environment-specific sounds.

Usage:
    python record_samples.py --category engine --count 10
    python record_samples.py --category pig --count 5 --duration 5
    python record_samples.py --list-devices
"""

import sys
import os
import wave
import shutil
import pickle
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import pyaudio

from resampleaudio import resample_audio
from createspectrogram import create_spectrogram
from logger_config import setup_logging, get_logger, log_exceptions


# ============================================================================
# Configuration
# ============================================================================

CUSTOM_SOUNDS_DIR = Path("./sounds/custom")
ESC_SOUNDS_DIR = Path("./ESC-50-master/sounds")
ESC_SPECTROGRAMS_DIR = Path("./ESC-50-master/spectrograms")
LABELS_FILE = Path("./mylabels.txt")

# PyAudio recording parameters
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100       # Record at 44100 Hz (macOS default), resample_audio handles downsampling
CHUNK = 1024

# Initialize logging
setup_logging()
logger = get_logger(__name__)


# ============================================================================
# Audio Device Management
# ============================================================================

def list_audio_devices() -> List[Dict]:
    """List available audio input devices."""
    pa = pyaudio.PyAudio()
    devices = []

    print("\nAvailable Audio Input Devices:")
    print("-" * 50)

    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0:
            devices.append({
                "index": i,
                "name": info["name"],
                "channels": info["maxInputChannels"],
                "rate": int(info["defaultSampleRate"]),
            })
            marker = " *" if i == pa.get_default_input_device_info()["index"] else ""
            print(f"  [{i}] {info['name']} (channels: {info['maxInputChannels']}, "
                  f"rate: {int(info['defaultSampleRate'])}){marker}")

    pa.terminate()
    print(f"\n  * = default device")
    return devices


# ============================================================================
# Recording
# ============================================================================

@log_exceptions(reraise=True)
def record_clip(
    duration: float = 5.0,
    device_index: Optional[int] = None,
) -> bytes:
    """
    Record an audio clip from the microphone.

    Args:
        duration: Recording duration in seconds
        device_index: PyAudio device index (None = default)

    Returns:
        Raw audio bytes
    """
    pa = pyaudio.PyAudio()

    stream_kwargs = {
        "format": FORMAT,
        "channels": CHANNELS,
        "rate": RATE,
        "input": True,
        "frames_per_buffer": CHUNK,
    }
    if device_index is not None:
        stream_kwargs["input_device_index"] = device_index

    stream = pa.open(**stream_kwargs)

    print(f"  Recording for {duration} seconds...")
    frames = []
    num_chunks = int(RATE / CHUNK * duration)

    for _ in range(num_chunks):
        data = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(data)

    stream.stop_stream()
    stream.close()
    pa.terminate()

    print("  Done.")
    return b"".join(frames)


def save_wav(
    audio_bytes: bytes,
    output_path: str,
    sample_rate: int = RATE,
    channels: int = CHANNELS,
    sample_width: int = 2,  # 16-bit = 2 bytes
) -> None:
    """Save raw audio bytes to a WAV file."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(output), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_bytes)

    logger.debug(f"Saved WAV: {output_path}")


# ============================================================================
# Label Management
# ============================================================================

def load_labels() -> Dict[int, str]:
    """Load category labels from pickle file."""
    if not LABELS_FILE.exists():
        raise FileNotFoundError(f"Labels file not found: {LABELS_FILE}")
    with open(LABELS_FILE, "rb") as f:
        return pickle.load(f)


def backup_labels() -> Path:
    """Create a backup of the labels file."""
    backup_path = LABELS_FILE.with_suffix(".txt.bak")
    shutil.copy2(str(LABELS_FILE), str(backup_path))
    logger.info(f"Labels backed up to: {backup_path}")
    return backup_path


def add_category_if_new(labels: Dict[int, str], category_name: str) -> int:
    """
    Check if category exists, add it if new.

    Returns:
        The category code
    """
    for code, name in labels.items():
        if name == category_name:
            logger.info(f"Category '{category_name}' exists (code: {code})")
            return code

    # New category
    backup_labels()
    new_code = max(labels.keys()) + 1
    labels[new_code] = category_name

    # Save atomically
    tmp_path = LABELS_FILE.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(labels, f)
    os.replace(str(tmp_path), str(LABELS_FILE))

    logger.info(f"Added new category: '{category_name}' (code: {new_code})")
    return new_code


# ============================================================================
# Recording Pipeline
# ============================================================================

def record_and_process(
    category: str,
    count: int = 10,
    duration: float = 5.0,
    device_index: Optional[int] = None,
) -> List[str]:
    """
    Record multiple audio clips and process them through the pipeline.

    Args:
        category: Sound category name
        count: Number of clips to record
        duration: Duration of each clip in seconds
        device_index: PyAudio device index

    Returns:
        List of generated spectrogram paths
    """
    # Ensure category exists in labels
    labels = load_labels()
    add_category_if_new(labels, category)

    # Create directories
    custom_dir = CUSTOM_SOUNDS_DIR / category
    sounds_dir = ESC_SOUNDS_DIR / category
    spectrograms_dir = ESC_SPECTROGRAMS_DIR / category
    custom_dir.mkdir(parents=True, exist_ok=True)
    sounds_dir.mkdir(parents=True, exist_ok=True)
    spectrograms_dir.mkdir(parents=True, exist_ok=True)

    spectrograms = []

    print(f"\nRecording {count} clips for category '{category}'")
    print(f"Duration: {duration}s | Device: {'default' if device_index is None else device_index}")
    print("=" * 50)

    for i in range(count):
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        stem = f"rec_{timestamp}_{i}"

        print(f"\n[{i + 1}/{count}] Press Enter to start recording '{category}'...", end="")
        try:
            input()
        except EOFError:
            logger.warning("Non-interactive mode detected, recording automatically")

        # Record
        audio_bytes = record_clip(duration, device_index)

        # Save raw recording to custom archive
        raw_path = custom_dir / f"{stem}.wav"
        save_wav(audio_bytes, str(raw_path))
        logger.info(f"Raw recording saved: {raw_path}")

        # Resample to 22050 Hz, 5 seconds
        resampled_path = sounds_dir / f"{stem}.wav"
        resample_audio(str(raw_path), output_path=str(resampled_path))

        # Generate spectrogram
        spec_path = create_spectrogram(str(resampled_path), output_dir=str(spectrograms_dir))
        spectrograms.append(spec_path)

        print(f"  Spectrogram: {spec_path}")

    print(f"\n{'=' * 50}")
    print(f"Recorded {len(spectrograms)} clips for '{category}'")
    print(f"Raw audio: {custom_dir}")
    print(f"Spectrograms: {spectrograms_dir}")

    return spectrograms


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Record custom audio samples for sound classification training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--category",
        type=str,
        help="Sound category name (e.g., engine, pig, dog)",
    )

    parser.add_argument(
        "--count", "-n",
        type=int,
        default=10,
        help="Number of clips to record",
    )

    parser.add_argument(
        "--duration", "-t",
        type=float,
        default=5.0,
        help="Duration of each clip in seconds",
    )

    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Audio input device index (see --list-devices)",
    )

    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices and exit",
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    if args.list_devices:
        list_audio_devices()
        return

    if not args.category:
        print("Error: --category is required (e.g., --category engine)")
        sys.exit(1)

    try:
        record_and_process(
            category=args.category,
            count=args.count,
            duration=args.duration,
            device_index=args.device,
        )
    except KeyboardInterrupt:
        print("\n\nRecording interrupted by user")
        sys.exit(1)


if __name__ == "__main__":
    main()
