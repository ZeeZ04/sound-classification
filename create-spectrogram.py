import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import os
import librosa
import soundfile as sf
import matplotlib.pyplot as plt

resampled_audio = r'/Users/admin/develop/audio_capture/re-sampled-audio/rs-1.wav'
spectrogram = r'/Users/admin/develop/audio_capture/spectrograms/sp-1.png'

def create_spectrogram(audio_file, image_file):
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    wav, sr = librosa.load(audio_file)
    ms = librosa.feature.melspectrogram(y=wav, sr=sr)
    log_ms = librosa.power_to_db(ms, ref=np.max)
    librosa.display.specshow(log_ms, sr=sr)

    fig.savefig(image_file)
    plt.close(fig)


print('creating spectrogram')
create_spectrogram(resampled_audio, spectrogram)

print('spectrogram successfully created at ' + spectrogram )
