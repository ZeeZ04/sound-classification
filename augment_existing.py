"""
Audio Augmentation for Existing ESC-50 Samples.
Generates augmented audio variants and pipes them through the existing
resample → spectrogram pipeline to expand the training dataset.

Usage:
    python augment_existing.py --multiplier 4                         # all classes, 4x
    python augment_existing.py --multiplier 6 --weak-only             # weak classes only
    python augment_existing.py --categories engine,pig --multiplier 8  # specific classes
    python augment_existing.py --clean                                 # remove augmented files
    python augment_existing.py --dry-run                               # preview only
"""

import sys
import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
import librosa
import soundfile as sf

from resampleaudio import resample_audio, DEFAULT_SAMPLE_RATE, DEFAULT_DURATION
from createspectrogram import create_spectrogram
from logger_config import setup_logging, get_logger, log_exceptions


# ============================================================================
# Configuration
# ============================================================================

ESC_SOUNDS_DIR = Path("./ESC-50-master/sounds")
ESC_SPECTROGRAMS_DIR = Path("./ESC-50-master/spectrograms")
AUG_PREFIX = "aug_"

# Classes with lowest F1 scores from model_v5_test
WEAK_CLASSES = [
    "engine",           # 20% F1
    "pig",              # 25% F1
    "water_drops",      # 31% F1
    "keyboard_typing",  # 31% F1
    "helicopter",       # 33% F1
    "frog",             # 36% F1
    "door_wood_creaks", # 36% F1
]

# Initialize logging
setup_logging()
logger = get_logger(__name__)


# ============================================================================
# Augmentation Functions
# ============================================================================

def time_stretch(y: np.ndarray, sr: int, rate_range=(0.8, 1.2), rng=None) -> np.ndarray:
    """Stretch or compress audio in time domain."""
    if rng is None:
        rng = np.random.default_rng()
    rate = rng.uniform(rate_range[0], rate_range[1])
    return librosa.effects.time_stretch(y, rate=rate)


def pitch_shift(y: np.ndarray, sr: int, semitone_range=(-2, 2), rng=None) -> np.ndarray:
    """Shift pitch up or down by N semitones."""
    if rng is None:
        rng = np.random.default_rng()
    n_steps = rng.integers(semitone_range[0], semitone_range[1] + 1)
    if n_steps == 0:
        n_steps = 1  # always shift at least 1 semitone
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=float(n_steps))


def add_noise(y: np.ndarray, sr: int, snr_db_range=(15, 30), rng=None) -> np.ndarray:
    """Add white noise at a random SNR level."""
    if rng is None:
        rng = np.random.default_rng()
    snr_db = rng.uniform(snr_db_range[0], snr_db_range[1])
    signal_power = np.mean(y ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = rng.normal(0, np.sqrt(noise_power), len(y)).astype(y.dtype)
    return y + noise


def volume_variation(y: np.ndarray, sr: int, db_range=(-3, 3), rng=None) -> np.ndarray:
    """Scale audio volume randomly within a dB range."""
    if rng is None:
        rng = np.random.default_rng()
    db = rng.uniform(db_range[0], db_range[1])
    return y * (10 ** (db / 20))


def time_shift(y: np.ndarray, sr: int, shift_max_fraction=0.2, rng=None) -> np.ndarray:
    """Circularly shift audio left or right."""
    if rng is None:
        rng = np.random.default_rng()
    max_shift = int(len(y) * shift_max_fraction)
    shift = rng.integers(-max_shift, max_shift + 1)
    return np.roll(y, shift)


# All augmentation functions (same signature: y, sr, ..., rng)
AUGMENTATION_FNS = [time_stretch, pitch_shift, add_noise, volume_variation, time_shift]


# ============================================================================
# Core Augmentation Logic
# ============================================================================

@log_exceptions(reraise=False)
def augment_single_file(
    audio_path: Path,
    sounds_dir: Path,
    spectrograms_dir: Path,
    multiplier: int,
    rng: np.random.Generator,
) -> int:
    """
    Generate augmented variants of a single audio file.

    Args:
        audio_path: Path to original audio file
        sounds_dir: Directory to save augmented audio
        spectrograms_dir: Directory to save augmented spectrograms
        multiplier: Number of augmented versions to create
        rng: Random number generator

    Returns:
        Number of augmented files successfully created
    """
    created = 0
    stem = audio_path.stem

    # Load original audio
    y_orig, sr = librosa.load(str(audio_path), sr=DEFAULT_SAMPLE_RATE)

    for i in range(multiplier):
        aug_stem = f"{AUG_PREFIX}{i}_{stem}"
        aug_wav = sounds_dir / f"{aug_stem}.wav"
        aug_png = spectrograms_dir / f"{aug_stem}.png"

        # Skip if spectrogram already exists
        if aug_png.exists():
            created += 1
            continue

        # Apply 2-3 random augmentations
        y_aug = y_orig.copy()
        n_augs = rng.integers(2, 4)  # 2 or 3
        chosen_fns = rng.choice(len(AUGMENTATION_FNS), size=n_augs, replace=False)

        for fn_idx in chosen_fns:
            y_aug = AUGMENTATION_FNS[fn_idx](y_aug, sr, rng=rng)

        # Save augmented wav
        sounds_dir.mkdir(parents=True, exist_ok=True)
        sf.write(str(aug_wav), y_aug, sr)

        # Re-standardize to 5 seconds (time_stretch changes duration)
        resample_audio(
            str(aug_wav),
            output_path=str(aug_wav),
            target_sr=DEFAULT_SAMPLE_RATE,
            target_duration=DEFAULT_DURATION,
        )

        # Generate spectrogram
        spectrograms_dir.mkdir(parents=True, exist_ok=True)
        create_spectrogram(str(aug_wav), output_dir=str(spectrograms_dir))

        created += 1

    return created


def augment_category(
    category: str,
    multiplier: int,
    seed: int = 42,
) -> int:
    """
    Augment all original audio files for a single category.

    Args:
        category: Category name (e.g. 'engine')
        multiplier: Augmented versions per original
        seed: Random seed for reproducibility

    Returns:
        Total augmented files created
    """
    sounds_dir = ESC_SOUNDS_DIR / category
    spectrograms_dir = ESC_SPECTROGRAMS_DIR / category

    if not sounds_dir.exists():
        logger.warning(f"Sounds directory not found: {sounds_dir}")
        return 0

    # Get original files only (exclude aug_ files)
    originals = sorted([
        f for f in sounds_dir.glob("*.wav")
        if not f.name.startswith(AUG_PREFIX)
    ])

    if not originals:
        logger.warning(f"No original audio files found in {sounds_dir}")
        return 0

    logger.info(f"Augmenting '{category}': {len(originals)} originals × {multiplier} = {len(originals) * multiplier} new files")

    total = 0
    rng = np.random.default_rng(seed)

    for idx, audio_path in enumerate(originals, 1):
        created = augment_single_file(audio_path, sounds_dir, spectrograms_dir, multiplier, rng)
        total += created or 0

        if idx % 10 == 0:
            logger.info(f"  Progress: {idx}/{len(originals)} files ({total} augmented)")

    logger.info(f"  Completed '{category}': {total} augmented files")
    return total


# ============================================================================
# Clean
# ============================================================================

def clean_augmented(categories: List[str]) -> int:
    """
    Remove all augmented files (aug_*) for the given categories.

    Returns:
        Number of files removed
    """
    removed = 0

    for category in categories:
        for base_dir in [ESC_SOUNDS_DIR, ESC_SPECTROGRAMS_DIR]:
            cat_dir = base_dir / category
            if not cat_dir.exists():
                continue

            for f in cat_dir.iterdir():
                if f.name.startswith(AUG_PREFIX):
                    f.unlink()
                    removed += 1

        logger.info(f"Cleaned augmented files for '{category}'")

    logger.info(f"Total files removed: {removed}")
    return removed


# ============================================================================
# Category Selection
# ============================================================================

def get_categories(categories_arg: str, weak_only: bool) -> List[str]:
    """Resolve which categories to process."""
    if weak_only:
        return WEAK_CLASSES

    if categories_arg == "all":
        if not ESC_SOUNDS_DIR.exists():
            logger.error(f"Sounds directory not found: {ESC_SOUNDS_DIR}")
            return []
        return sorted([d.name for d in ESC_SOUNDS_DIR.iterdir() if d.is_dir()])

    return [c.strip() for c in categories_arg.split(",") if c.strip()]


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Augment existing ESC-50 audio samples to expand training dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--multiplier", "-m",
        type=int,
        default=4,
        help="Number of augmented versions per original sample",
    )

    parser.add_argument(
        "--categories", "-c",
        type=str,
        default="all",
        help="Comma-separated categories to augment, or 'all'",
    )

    parser.add_argument(
        "--weak-only",
        action="store_true",
        help=f"Only augment weak classes: {', '.join(WEAK_CLASSES)}",
    )

    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove all augmented files (aug_*) and exit",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be generated without processing",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    categories = get_categories(args.categories, args.weak_only)

    if not categories:
        logger.error("No categories to process")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info(f"Audio Augmentation")
    logger.info(f"Categories: {len(categories)}")
    logger.info(f"Multiplier: {args.multiplier}")
    logger.info("=" * 60)

    # Clean mode
    if args.clean:
        clean_augmented(categories)
        return

    # Dry run mode
    if args.dry_run:
        total_originals = 0
        for cat in categories:
            sounds_dir = ESC_SOUNDS_DIR / cat
            if sounds_dir.exists():
                originals = [f for f in sounds_dir.glob("*.wav") if not f.name.startswith(AUG_PREFIX)]
                count = len(originals)
                total_originals += count
                print(f"  {cat}: {count} originals → {count * args.multiplier} augmented")

        total_new = total_originals * args.multiplier
        print(f"\nTotal: {total_originals} originals → {total_new} new files")
        print(f"Estimated disk: ~{total_new * 80 / 1024:.0f} MB (audio + spectrograms)")
        return

    # Run augmentation
    grand_total = 0
    for cat in categories:
        total = augment_category(cat, args.multiplier, seed=args.seed)
        grand_total += total

    logger.info("=" * 60)
    logger.info(f"Augmentation complete: {grand_total} total new files")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
