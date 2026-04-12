# Audio Capture - ML Sound Classification System

A deep learning sound classification system that captures audio, generates spectrograms, and classifies 50 environmental sounds using transfer learning with EfficientNetB0. Achieves **96.35% accuracy** on the ESC-50 dataset. Designed for real-time audio monitoring and alarm detection.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-FF6F00?logo=tensorflow)
![Accuracy](https://img.shields.io/badge/Accuracy-96.35%25-brightgreen)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- 🧠 **Transfer Learning** - EfficientNetB0 backbone fine-tuned on ESC-50 spectrograms
- 🎤 **Real-time Audio Capture** - Continuous monitoring with configurable thresholds
- 📊 **Spectrogram Generation** - Mel-spectrograms via librosa for CNN input
- 🔔 **Alarm Detection** - Triggers alerts for configurable sound categories
- 🌐 **REST API** - Flask-based prediction API
- 📧 **Email Notifications** - Gmail integration for alarm alerts
- 🐳 **Docker Support** - Containerized API deployment
- 📈 **Data Augmentation** - SpecAugment + audio-level augmentation (5x data expansion)

## Model Progression

| Version | Architecture | Accuracy | Notes |
|---------|-------------|:--------:|-------|
| v5 | Custom CNN | 64.25% | Baseline, ESC-50 only |
| v7 | Custom CNN | 91.95% | + 5x data augmentation |
| **v10** | **EfficientNetB0** | **96.35%** | **Transfer learning + fine-tuning** |

The current model (v10) classifies all 50 ESC-50 sound categories with every class achieving above 90% F1-score. Eight classes achieve perfect 100% F1: car_horn, siren, clapping, chirping_birds, sheep, clock_alarm, clock_tick, and rooster.

## Sound Categories

50 environmental sounds across 5 domains:

- **Animals**: dog, cat, crow, frog, hen, rooster, sheep, pig, cow, insects, chirping_birds, crickets
- **Natural**: rain, wind, thunderstorm, sea_waves, crackling_fire, water_drops, pouring_water
- **Human**: coughing, sneezing, breathing, laughing, crying_baby, clapping, footsteps, drinking_sipping, snoring, brushing_teeth
- **Urban**: car_horn, siren, engine, train, helicopter, airplane, chainsaw, hand_saw, fireworks
- **Domestic**: door_wood_knock, door_wood_creaks, clock_alarm, clock_tick, keyboard_typing, mouse_click, vacuum_cleaner, washing_machine, toilet_flush, can_opening, glass_breaking

## Installation

### Prerequisites

- Python 3.12+
- macOS with Homebrew (for PortAudio, required for real-time audio capture)

### Setup

```bash
# Install PortAudio (macOS - needed for real-time audio capture)
brew install portaudio

# Clone and setup
git clone https://github.com/yourusername/audio_capture.git
cd audio_capture

# Create virtual environment
python3.12 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Download ESC-50 Dataset

```bash
# Required for training. Download from:
# https://github.com/karolpiczak/ESC-50
# Extract ESC-50-master.zip to project root
```

## Usage

### Training

```bash
# Custom CNN (legacy)
python train_model.py model_v5 --epochs 30

# Transfer learning with EfficientNet (recommended)
python train_model.py model_v10 \
    --model-type transfer \
    --base efficientnet \
    --fine-tune \
    --epochs 100 \
    --warmup-epochs 10 \
    --fine-tune-layers 30 \
    --batch-size 16

# Resume training from checkpoint
python train_model.py model_v10_continued \
    --resume models/model_v10_efficientnet_best.keras \
    --initial-epoch 50 \
    --epochs 100

# With data augmentation
python train_model.py model_v10_aug \
    --model-type transfer \
    --base efficientnet \
    --augment \
    --fine-tune
```

#### Training CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--model-type` | custom | `custom` (CNN) or `transfer` (pretrained backbone) |
| `--base` | vgg16 | Backbone: `vgg16` or `efficientnet` |
| `--fine-tune` | off | Two-stage: frozen warm-up then fine-tune top layers |
| `--warmup-epochs` | 10 | Epochs for frozen backbone warm-up stage |
| `--fine-tune-layers` | 20 | Number of backbone layers to unfreeze |
| `--fine-tune-lr` | 1e-5 | Learning rate for fine-tuning stage |
| `--augment` | off | Apply SpecAugment data augmentation |
| `--class-weight` | off | Balanced class weights for imbalanced data |
| `--resume` | - | Path to .keras model to resume from |
| `--initial-epoch` | 0 | Epoch number to resume from |

### Real-time Audio Monitoring

```bash
# Start monitoring (threshold adjusts sensitivity)
python audio_capture_detect_alarm.py 20
```

### Run Web API

```bash
# Start Flask server
python app.py
```

### API Endpoints

```bash
# Web interface
GET http://localhost:5000/

# Predict from spectrogram (form)
POST http://localhost:5000/predict
Content-Type: application/x-www-form-urlencoded
sound=path/to/spectrogram.png

# Predict from spectrogram (JSON API)
POST http://localhost:5000/predict_api
Content-Type: application/json
{"sound": "path/to/spectrogram.png"}
```

### Docker Deployment

```bash
# Build and run
docker compose up --build

# Or manually
docker build -t audio-capture-api .
docker run -p 5000:5000 audio-capture-api

# Test
curl -X POST http://localhost:5000/predict_api \
  -H "Content-Type: application/json" \
  -d '{"sound": "ESC-50-master/spectrograms/siren/1-31482-A-42.png"}'
```

### Generate Comparison Charts

```bash
# Generate thesis-quality figures in figures/ directory
python compare_models.py --dpi 300
```

## Architecture

### Current Model (v10) - EfficientNetB0 Fine-tuned

```
Input (224x224x3 spectrogram)
  |
  v
EfficientNetPreprocessing (pass-through, model handles internally)
  |
  v
EfficientNetB0 Backbone (pretrained ImageNet, top 30 layers fine-tuned)
  |
  v
GlobalAveragePooling2D
  |
  v
Dense(256, ReLU) + Dropout(0.5)
  |
  v
Dense(50, Softmax) --> 50-class output
```

**Training approach**: Two-stage fine-tuning
1. **Stage 1 (10 epochs)**: Frozen backbone, train classification head at LR=1e-4
2. **Stage 2 (90 epochs)**: Unfreeze top 30 backbone layers, fine-tune at LR=1e-5

### Legacy Custom CNN

```
Conv2D(32) + BatchNorm + MaxPool + Dropout(0.25)
Conv2D(64) + BatchNorm + MaxPool + Dropout(0.25)
Conv2D(128) + BatchNorm + MaxPool + Dropout(0.25)
Conv2D(128) + BatchNorm + MaxPool + Dropout(0.25)
Flatten -> Dense(256) -> Dense(128) -> Dense(50, Softmax)
```

## Project Structure

```
audio_capture/
├── app.py                         # Flask REST API
├── train_model.py                 # Training pipeline (custom + transfer)
├── predict_sound_category.py      # Inference module
├── model_architecture.py          # Custom CNN architecture
├── model_architecture_transfer.py # Transfer learning (VGG16/EfficientNet)
├── data_augmentation.py           # SpecAugment augmentation layers
├── augment_existing.py            # Audio-level augmentation pipeline
├── createspectrogram.py           # Mel-spectrogram generation
├── resampleaudio.py               # Audio resampling utilities
├── audio_capture_detect_alarm.py  # Real-time audio monitoring
├── compare_models.py              # Model comparison visualization
├── migrate_model.py               # Model format migration tool
├── logger_config.py               # Centralized logging
├── sendmail.py                    # Gmail alert notifications
├── requirements.txt               # Full dependencies
├── requirements-api.txt           # API-only dependencies (Docker)
├── Dockerfile                     # API container definition
├── docker-compose.yml             # Container orchestration
├── mylabels.txt                   # 50-class label mappings
├── alarm_categories.txt           # Alarm trigger categories
├── templates/
│   └── index.html                 # Web interface
├── models/                        # Trained models
│   ├── model_v10_efficientnet_best.keras  # Production model (17MB)
│   ├── model_v7_expanded_best.keras       # Custom CNN milestone
│   └── model_v5_test_best.keras           # Baseline milestone
├── figures/                       # Thesis comparison charts
├── ESC-50-master/                 # Dataset (not tracked)
└── logs/                          # Application logs
```

## Datasets & Licensing

### Datasets Used

| Dataset | Usage | License | Link |
|---------|-------|---------|------|
| **ESC-50** | Training data (2,000 audio clips, 50 classes, 5x augmented to 10,000) | CC BY-NC 4.0 | [GitHub](https://github.com/karolpiczak/ESC-50) |
| **ImageNet** | Pretrained EfficientNetB0 backbone weights (via TensorFlow) | Research use | [image-net.org](https://www.image-net.org/) |
| **UrbanSound8K** | Tested during development but **removed from final model** due to class imbalance | CC BY-NC 3.0 | [urbansounddataset.weebly.com](https://urbansounddataset.weebly.com/) |

### Important Notice

> **This project uses non-commercial datasets.** The ESC-50 dataset is licensed under Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0). The trained model and this project are intended for **research and educational purposes only** and cannot be used for commercial applications without replacing the training data with commercially licensed alternatives.

### Reproducing Results

```bash
# 1. Download ESC-50 dataset
git clone https://github.com/karolpiczak/ESC-50.git ESC-50-master

# 2. Generate spectrograms from audio files
python createspectrogram.py

# 3. Augment training data (5x expansion)
python augment_existing.py --factor 5

# 4. Train the model (EfficientNetB0 with fine-tuning)
python train_model.py model_v10_efficientnet \
    --model-type transfer \
    --base efficientnet \
    --fine-tune \
    --epochs 100 \
    --warmup-epochs 10 \
    --fine-tune-layers 30 \
    --batch-size 16

# 5. Evaluate
cat models/model_v10_efficientnet_classification_report.json
```

### ESC-50 Citation

If using this project for academic work, please cite the ESC-50 dataset:

```
K. J. Piczak. ESC: Dataset for Environmental Sound Classification.
Proceedings of the 23rd ACM International Conference on Multimedia,
Brisbane, Australia, 2015.
```

## References

- [ESC-50 Dataset](https://github.com/karolpiczak/ESC-50) - Environmental Sound Classification
- [EfficientNet](https://arxiv.org/abs/1905.11946) - Rethinking Model Scaling for CNNs
- [Librosa](https://librosa.org/) - Audio analysis library
- [SpecAugment](https://arxiv.org/abs/1904.08779) - Data augmentation for audio

## License

MIT License - see [LICENSE](LICENSE) for details.

> **Note:** While the project source code is MIT licensed, the trained model weights are derived from non-commercial datasets (ESC-50, CC BY-NC 4.0). The model weights inherit the non-commercial restriction of the training data.

## Author

**Abdul Azeez Aris**
