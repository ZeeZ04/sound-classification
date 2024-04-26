import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import os
import librosa
import soundfile as sf
import matplotlib
import matplotlib.pyplot as plt
import sys
import time

test_resampled_audio = r'/Users/admin/develop/audio_capture/re-sampled-audio/rs-1.wav'
spectrogram_folder = r'/Users/admin/develop/audio_capture/spectrograms/'
matplotlib.use('agg') #this is important to enable calling from Flask thread

def create_spectrogram(audio_file):

    audio_file_name = os.path.basename(audio_file)
    split_tup = os.path.splitext(audio_file_name)
    file_name = split_tup[0]
    file_extension = split_tup[1]
    spectrogam_file = spectrogram_folder + file_name + ".png"
    print('creating spectrogam file ' + spectrogam_file )
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    wav, sr = librosa.load(audio_file)
    ms = librosa.feature.melspectrogram(y=wav, sr=sr)
    log_ms = librosa.power_to_db(ms, ref=np.max)
    librosa.display.specshow(log_ms, sr=sr)

    fig.savefig(spectrogam_file)
    plt.close(fig)
    return spectrogam_file

if __name__ == "__main__":
    print(sys.argv)
    if(len(sys.argv) > 1 ):
        create_spectrogram(sys.argv[1])

# print('creating spectrogram')
# create_spectrogram(resampled_audio, spectrogram)
#
# print('spectrogram successfully created at ' + spectrogram )
