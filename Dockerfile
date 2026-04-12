FROM python:3.12-slim

WORKDIR /app

# System dependencies for librosa/soundfile
RUN apt-get update && \
    apt-get install -y --no-install-recommends libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

# Python dependencies (API-only, no PyAudio)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Application source
COPY app.py predict_sound_category.py model_architecture.py \
     model_architecture_transfer.py data_augmentation.py \
     createspectrogram.py logger_config.py sendmail.py \
     resampleaudio.py ./
COPY templates/ templates/

# Model and data files
COPY mylabels.txt alarm_categories.txt ./
COPY models/model_v10_efficientnet_best.keras models/

# Create logs directory
RUN mkdir -p logs

ENV FLASK_APP=app.py
ENV FLASK_ENV=production
EXPOSE 5000

CMD ["python", "-m", "flask", "run", "--host=0.0.0.0"]
