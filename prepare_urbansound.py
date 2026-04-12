"""
UrbanSound8K Dataset Integration Script.
Maps UrbanSound8K classes to ESC-50 labels, resamples audio, and generates
spectrograms to expand the training dataset.

Requires manual download of UrbanSound8K from:
https://urbansounddataset.weebly.com/urbansound8k.html

Expected structure:
    datasets/UrbanSound8K/
    ├── metadata/UrbanSound8K.csv
    └── audio/fold1/ ... fold10/

Usage:
    python prepare_urbansound.py --merge                              # merge overlapping classes
    python prepare_urbansound.py --merge --include-new                # also add new classes
    python prepare_urbansound.py --merge --max-per-class 40 --dry-run # preview
"""

import sys
import os
import shutil
import pickle
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

from resampleaudio import resample_audio
from createspectrogram import create_spectrogram
from logger_config import setup_logging, get_logger, log_exceptions


# ============================================================================
# Configuration
# ============================================================================

DEFAULT_DATASET_DIR = Path("./datasets/UrbanSound8K")
ESC_SOUNDS_DIR = Path("./ESC-50-master/sounds")
ESC_SPECTROGRAMS_DIR = Path("./ESC-50-master/spectrograms")
LABELS_FILE = Path("./mylabels.txt")
US8K_PREFIX = "us8k_"

# Mapping from UrbanSound8K class names to ESC-50 category names
# Only classes that have a direct match in ESC-50
US8K_TO_ESC50 = {
    "dog_bark": "dog",           # ESC-50 code 0
    "car_horn": "car_horn",      # ESC-50 code 24
    "engine_idling": "engine",   # ESC-50 code 32
    "siren": "siren",            # ESC-50 code 46
}

# UrbanSound8K classes that don't exist in ESC-50
US8K_NEW_CLASSES = [
    "air_conditioner",
    "children_playing",
    "drilling",
    "gun_shot",
    "jackhammer",
    "street_music",
]

# Initialize logging
setup_logging()
logger = get_logger(__name__)


# ============================================================================
# Label Management
# ============================================================================

def load_labels() -> Dict[int, str]:
    """Load category labels from pickle file."""
    if not LABELS_FILE.exists():
        raise FileNotFoundError(f"Labels file not found: {LABELS_FILE}")
    with open(LABELS_FILE, "rb") as f:
        return pickle.load(f)


def save_labels(labels: Dict[int, str]) -> None:
    """Save labels to pickle file (atomic write)."""
    tmp_path = LABELS_FILE.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(labels, f)
    os.replace(str(tmp_path), str(LABELS_FILE))
    logger.info(f"Updated labels file: {len(labels)} categories")


def backup_labels() -> Path:
    """Create a backup of the labels file."""
    backup_path = LABELS_FILE.with_suffix(".txt.bak")
    shutil.copy2(str(LABELS_FILE), str(backup_path))
    logger.info(f"Labels backed up to: {backup_path}")
    return backup_path


def get_or_add_category(labels: Dict[int, str], category_name: str) -> int:
    """Get existing code for category, or assign a new one."""
    # Check if category already exists
    for code, name in labels.items():
        if name == category_name:
            return code

    # Assign new code
    new_code = max(labels.keys()) + 1
    labels[new_code] = category_name
    logger.info(f"Added new category: '{category_name}' (code: {new_code})")
    return new_code


# ============================================================================
# Dataset Validation & Loading
# ============================================================================

def validate_dataset(dataset_dir: Path) -> bool:
    """Check that UrbanSound8K dataset exists and has expected structure."""
    if not dataset_dir.exists():
        logger.error(f"Dataset directory not found: {dataset_dir}")
        logger.error("Download UrbanSound8K from: https://urbansounddataset.weebly.com/urbansound8k.html")
        return False

    csv_path = dataset_dir / "metadata" / "UrbanSound8K.csv"
    if not csv_path.exists():
        logger.error(f"Metadata CSV not found: {csv_path}")
        return False

    fold1 = dataset_dir / "audio" / "fold1"
    if not fold1.exists():
        logger.error(f"Audio fold not found: {fold1}")
        return False

    return True


def load_metadata(dataset_dir: Path) -> pd.DataFrame:
    """Load UrbanSound8K metadata CSV with full audio paths."""
    csv_path = dataset_dir / "metadata" / "UrbanSound8K.csv"
    df = pd.read_csv(csv_path)

    # Build full audio paths
    df["audio_path"] = df.apply(
        lambda row: str(dataset_dir / "audio" / f"fold{row['fold']}" / row["slice_file_name"]),
        axis=1,
    )

    logger.info(f"Loaded metadata: {len(df)} samples across {df['class'].nunique()} classes")

    # Log class distribution
    for cls, count in df["class"].value_counts().items():
        logger.info(f"  {cls}: {count} samples")

    return df


# ============================================================================
# Processing
# ============================================================================

@log_exceptions(reraise=False)
def process_audio_file(
    audio_path: str,
    target_category: str,
    original_filename: str,
) -> Optional[str]:
    """
    Process a single UrbanSound8K audio file through the pipeline.

    Returns:
        Path to generated spectrogram, or None on failure
    """
    sounds_dir = ESC_SOUNDS_DIR / target_category
    spectrograms_dir = ESC_SPECTROGRAMS_DIR / target_category
    sounds_dir.mkdir(parents=True, exist_ok=True)
    spectrograms_dir.mkdir(parents=True, exist_ok=True)

    # Output filename with prefix
    out_stem = f"{US8K_PREFIX}{Path(original_filename).stem}"
    out_wav = sounds_dir / f"{out_stem}.wav"
    out_png = spectrograms_dir / f"{out_stem}.png"

    # Skip if spectrogram already exists
    if out_png.exists():
        return str(out_png)

    # Check source exists
    if not Path(audio_path).exists():
        logger.warning(f"Source audio not found: {audio_path}")
        return None

    # Resample to 22050 Hz, 5 seconds
    resample_audio(audio_path, output_path=str(out_wav))

    # Generate spectrogram
    create_spectrogram(str(out_wav), output_dir=str(spectrograms_dir))

    return str(out_png)


def process_class(
    df_class: pd.DataFrame,
    us8k_class: str,
    target_category: str,
    max_per_class: Optional[int] = None,
) -> Dict:
    """
    Process all audio files for a single UrbanSound8K class.

    Returns:
        Stats dict with success/fail counts
    """
    files = df_class["audio_path"].tolist()
    filenames = df_class["slice_file_name"].tolist()

    if max_per_class and len(files) > max_per_class:
        # Random sample for balance
        rng = np.random.default_rng(42)
        indices = rng.choice(len(files), size=max_per_class, replace=False)
        files = [files[i] for i in indices]
        filenames = [filenames[i] for i in indices]

    logger.info(f"Processing '{us8k_class}' → '{target_category}': {len(files)} files")

    success = 0
    failed = 0

    for idx, (audio_path, filename) in enumerate(zip(files, filenames), 1):
        result = process_audio_file(audio_path, target_category, filename)
        if result:
            success += 1
        else:
            failed += 1

        if idx % 50 == 0:
            logger.info(f"  Progress: {idx}/{len(files)}")

    stats = {"class": us8k_class, "target": target_category, "total": len(files),
             "success": success, "failed": failed}
    logger.info(f"  Completed: {success} success, {failed} failed")
    return stats


# ============================================================================
# Main Processing
# ============================================================================

def process_all(
    dataset_dir: Path,
    merge_overlapping: bool = True,
    include_new_classes: bool = False,
    max_per_class: Optional[int] = None,
    specific_classes: Optional[List[str]] = None,
    dry_run: bool = False,
) -> List[Dict]:
    """
    Process the entire UrbanSound8K dataset.

    Args:
        dataset_dir: Path to UrbanSound8K directory
        merge_overlapping: Map overlapping classes to ESC-50 categories
        include_new_classes: Add non-overlapping classes as new categories
        max_per_class: Limit samples per class for balance
        specific_classes: Only process these US8K classes
        dry_run: Preview without processing

    Returns:
        List of stats dicts per class
    """
    if not validate_dataset(dataset_dir):
        return []

    df = load_metadata(dataset_dir)
    labels = load_labels()

    # Determine which classes to process
    classes_to_process = {}  # us8k_class -> target_category

    if merge_overlapping:
        for us8k_class, esc_category in US8K_TO_ESC50.items():
            if specific_classes and us8k_class not in specific_classes:
                continue
            classes_to_process[us8k_class] = esc_category

    if include_new_classes:
        for us8k_class in US8K_NEW_CLASSES:
            if specific_classes and us8k_class not in specific_classes:
                continue
            classes_to_process[us8k_class] = us8k_class

    if not classes_to_process:
        logger.warning("No classes selected for processing. Use --merge and/or --include-new.")
        return []

    logger.info("=" * 60)
    logger.info("UrbanSound8K Integration")
    logger.info(f"Classes to process: {len(classes_to_process)}")
    if max_per_class:
        logger.info(f"Max per class: {max_per_class}")
    logger.info("=" * 60)

    # Dry run — just report
    if dry_run:
        for us8k_class, target in classes_to_process.items():
            count = len(df[df["class"] == us8k_class])
            actual = min(count, max_per_class) if max_per_class else count
            mapping = f"→ '{target}'" + (" (NEW)" if us8k_class in US8K_NEW_CLASSES else " (merge)")
            print(f"  {us8k_class} ({count} available, {actual} to use) {mapping}")
        return []

    # Backup labels before any modifications
    backup_labels()

    # Process each class
    all_stats = []
    for us8k_class, target_category in classes_to_process.items():
        # Ensure category exists in labels
        if us8k_class in US8K_NEW_CLASSES:
            get_or_add_category(labels, target_category)

        df_class = df[df["class"] == us8k_class]
        stats = process_class(df_class, us8k_class, target_category, max_per_class)
        all_stats.append(stats)

    # Save updated labels if new classes were added
    if include_new_classes:
        save_labels(labels)

    # Summary
    logger.info("=" * 60)
    total_success = sum(s["success"] for s in all_stats)
    total_failed = sum(s["failed"] for s in all_stats)
    logger.info(f"Integration complete: {total_success} processed, {total_failed} failed")
    logger.info("=" * 60)

    return all_stats


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Integrate UrbanSound8K dataset with ESC-50 training data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=str(DEFAULT_DATASET_DIR),
        help="Path to UrbanSound8K directory",
    )

    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge overlapping classes (dog_bark→dog, car_horn, engine_idling→engine, siren)",
    )

    parser.add_argument(
        "--include-new",
        action="store_true",
        help="Add non-overlapping UrbanSound8K classes as new categories",
    )

    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="Comma-separated UrbanSound8K classes to process (default: all applicable)",
    )

    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Limit samples per class for balance control",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be processed without doing it",
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    specific_classes = None
    if args.classes:
        specific_classes = [c.strip() for c in args.classes.split(",")]

    if not args.merge and not args.include_new:
        logger.error("Must specify --merge and/or --include-new")
        print("Error: Use --merge to map overlapping classes, --include-new to add new classes")
        sys.exit(1)

    process_all(
        dataset_dir=Path(args.dataset_dir),
        merge_overlapping=args.merge,
        include_new_classes=args.include_new,
        max_per_class=args.max_per_class,
        specific_classes=specific_classes,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
