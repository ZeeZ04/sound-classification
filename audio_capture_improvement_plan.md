# Audio Capture - Model Improvement Plan

## Current State
- **Model:** v7_expanded
- **Accuracy:** 91.95%
- **Training data:** 10,000 spectrograms (ESC-50 with 5x augmentation)
- **Classes:** 50 environmental sounds

---

## Phase 1: UrbanSound8K Integration

### Goal
Add UrbanSound8K dataset to boost accuracy on urban sounds (dog, car_horn, engine, siren) — targeting **93-95%** overall accuracy.

### Prerequisites
✅ UrbanSound8K downloaded and extracted to `datasets/UrbanSound8K/`

### Step 1: Process Overlapping Classes
```bash
cd ~/Desktop/audio_capture
source venv/bin/activate
python prepare_urbansound.py --merge
```

This maps:
- `dog_bark` → `dog` (1000 samples)
- `car_horn` → `car_horn` (429 samples)
- `engine_idling` → `engine` (1000 samples)
- `siren` → `siren` (929 samples)

Total: ~3,358 new samples added to existing ESC-50 data.

### Step 2: Retrain Model
```bash
python train_model.py model_v8_urbansound --epochs 50 --batch-size 16 --class-weight
```

### Step 3: Evaluate
Compare classification reports:
```bash
cat models/model_v7_expanded_classification_report.json
cat models/model_v8_urbansound_classification_report.json
```

Focus on improvements in: dog, car_horn, engine, siren, helicopter, airplane

---

## Phase 2: Target Weak Classes (If Needed)

### Current Weakest Classes (v7_expanded)
| Class | F1-Score | Issue |
|-------|----------|-------|
| drinking_sipping | 77.1% | Confusion with similar sounds |
| mouse_click | 79.5% | Low recall (72.5%) |
| helicopter | 81.0% | Confused with engine |
| airplane | 83.8% | Low recall (77.5%) |
| train | 84.7% | Confused with engine/mechanical |

### Options
1. More aggressive augmentation for weak classes (10x instead of 5x)
2. Mixup augmentation during training
3. External data from FreeSound/AudioSet

---

## Success Criteria

| Metric | v7_expanded | Target v8 |
|--------|-------------|-----------|
| Overall Accuracy | 91.95% | 93%+ |
| dog F1 | 93.7% | 95%+ |
| car_horn F1 | 88.0% | 92%+ |
| engine F1 | 87.7% | 92%+ |
| siren F1 | 96.1% | 97%+ |

---

## Claude Code Commands

### Execute Phase 1
```bash
cd ~/Desktop/audio_capture
source venv/bin/activate

# Process UrbanSound8K (adds spectrograms to existing data)
python prepare_urbansound.py --merge

# Retrain with expanded dataset
python train_model.py model_v8_urbansound --epochs 50 --batch-size 16 --class-weight

# Show results
cat models/model_v8_urbansound_classification_report.json
```

---

## Notes
- UrbanSound8K is CC BY-NC 3.0 (non-commercial use only)
- Processing takes ~30-60 minutes
- Training takes 1-2 hours on CPU, 15-30 min on GPU

---
---

# Completed Enhancements (April 2026)

Everything above was the original plan. Below documents what was actually implemented and the results achieved.

---

## Phase 1 Result: UrbanSound8K Integration

**Status: Completed, then superseded**

- UrbanSound8K data was processed and merged (3,358 spectrograms with `us8k_` prefix)
- model_v8_urbansound trained: **91.69% accuracy**
- **Problem discovered**: Adding samples to only 4 of 50 classes created imbalance that hurt non-urban classes (keyboard_typing dropped 8%, fireworks dropped 8%, drinking_sipping dropped 4%)
- **Decision**: Removed UrbanSound8K data, pivoted to transfer learning instead

---

## Phase 2 Result: Transfer Learning (EfficientNetB0)

**Status: Completed — 96.35% accuracy**

Instead of more data, we used a better architecture. EfficientNetB0 pretrained on ImageNet, fine-tuned on balanced ESC-50 spectrograms.

### Model Progression
| Version | Architecture | Accuracy | Key Change |
|---------|-------------|:--------:|------------|
| v5_test | Custom CNN | 64.25% | Baseline |
| v7_expanded | Custom CNN | 91.95% | + 5x data augmentation |
| v8_urbansound | Custom CNN | 91.69% | + UrbanSound8K (caused imbalance) |
| v9_efficientnet | EfficientNetB0 (frozen) | 36.00% | Frozen backbone fails on spectrograms |
| v9_efficientnet_ft | EfficientNetB0 (fine-tuned, 50 epochs) | 91.55% | Fine-tuning works, not enough epochs |
| **v10_efficientnet** | **EfficientNetB0 (fine-tuned, 100 epochs)** | **96.35%** | **Final model** |

### Training Configuration (v10)
```bash
python train_model.py model_v10_efficientnet \
    --model-type transfer \
    --base efficientnet \
    --fine-tune \
    --epochs 100 \
    --warmup-epochs 10 \
    --fine-tune-layers 30 \
    --batch-size 16
```

- Stage 1 (epochs 1-10): Frozen backbone, train head at LR=1e-4
- Stage 2 (epochs 11-100): Top 30 backbone layers unfrozen, LR=1e-5

### Success Criteria Results
| Metric | v7_expanded | Target | v10_efficientnet | Status |
|--------|:-----------:|:------:|:----------------:|:------:|
| Overall Accuracy | 91.95% | 93%+ | **96.35%** | Exceeded |
| dog F1 | 93.7% | 95%+ | 93.7% | Same |
| car_horn F1 | 88.0% | 92%+ | **100%** | Exceeded |
| engine F1 | 87.7% | 92%+ | **96.3%** | Exceeded |
| siren F1 | 96.1% | 97%+ | **100%** | Exceeded |

### All Previously Weak Classes Fixed
| Class | v7 F1 | v10 F1 | Improvement |
|-------|:-----:|:------:|:-----------:|
| drinking_sipping | 77.1% | 92.3% | +15.2 pp |
| mouse_click | 79.5% | 92.3% | +12.8 pp |
| helicopter | 81.0% | 97.6% | +16.6 pp |
| airplane | 83.8% | 97.5% | +13.7 pp |
| train | 84.7% | 92.5% | +7.8 pp |

All 50 classes now above 90% F1. 8 classes at perfect 100%.

### Key Learnings
1. Frozen ImageNet backbone fails on spectrograms (~36%) — fine-tuning is essential
2. UrbanSound8K integration caused class imbalance — balanced data + better model > more data
3. Two-stage training (frozen warmup then fine-tune) is the correct approach
4. Lambda preprocessing layers break Keras 3.x serialization — replaced with custom Layer subclasses

---

## Phase 3: Production Hardening

**Status: Completed**

### Infrastructure Added
- **Docker containerization**: Dockerfile + docker-compose.yml + .dockerignore (tested, image builds and runs)
- **Flask API hardened**: Path traversal protection, structured JSON responses, error handling, /health endpoint, model pre-warming
- **Test suite**: 22 pytest tests covering model loading, prediction, API security (all passing)
- **Thesis visualizations**: compare_models.py generates 4 publication-quality charts
- **Models cleanup**: 2.5GB reduced to 348MB (kept 3 milestone models)
- **README rewrite**: Documents v10, transfer learning, Docker, CLI flags

### Code Fixes
- Lambda layer serialization fix (model_architecture_transfer.py)
- Model migration tool (migrate_model.py)
- python-dotenv added for email alerts
- Deprecated keras imports removed from app.py
- Training resume support (--resume, --initial-epoch flags)

### New Files Created
| File | Purpose |
|------|---------|
| model_architecture_transfer.py | EfficientNet/VGG16 transfer learning |
| data_augmentation.py | SpecAugment augmentation layers |
| migrate_model.py | Model format migration tool |
| compare_models.py | Thesis visualization charts |
| requirements-api.txt | Docker API dependencies |
| Dockerfile | Flask API container |
| docker-compose.yml | Container orchestration |
| .dockerignore | Build context exclusions |
| tests/test_prediction.py | 22 pytest tests |
