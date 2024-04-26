import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import os
import librosa
import soundfile as sf

resampled_audio_folder = '/Users/admin/develop/audio_capture/re-sampled-audio/'

def resample_audio(audio_file):
    print('loading sound file ' + audio_file)
    audio_signal , sr = librosa.load(audio_file)
    sr = 22050 # sample rate
    T = 5.0    # seconds
    final_audio_samples = int(T * sr)
    if len (audio_signal) < final_audio_samples:
        audio_signal = np.pad(audio_signal, (0, final_audio_samples - len(audio_signal)))
    else:
        audio_signal =  audio_signal[:final_audio_samples]
    resampled_audio_file = resampled_audio_folder + os.path.basename(audio_file)
    sf.write(resampled_audio_file, audio_signal, sr)
    print("saved re-sampled audio " + resampled_audio_file )
    return resampled_audio_file

# audio_data =  r'/Users/admin/develop/audio_capture/sounds/1.wav'
# resampled_audio = r'/Users/admin/develop/audio_capture/re-sampled-audio/rs-1.wav'
#
# print('loading file ' + audio_data)
# print('please wait...')
# audio_signal , sr = librosa.load(audio_data)
#
# print('audio loaded')
# print(type(audio_signal), type(sr))
# print(audio_signal.shape, sr)
#
# sr = 22050 # sample rate
# T = 2.0    # seconds
#
# final_audio_samples = int(T * sr)
#
# if len (audio_signal) < final_audio_samples:
#     audio_signal = np.pad(audio_signal, (0, final_audio_samples - len(audio_signal)))
# else:
#     audio_signal =  audio_signal[:final_audio_samples]
#
# # mfccs = librosa.feature.mfcc(y = audio_signal, sr = sample_rate, n_mfcc = 13)
#
# print(f'resampling to {T} seconds')
# sf.write(resampled_audio, audio_signal, sr)
#
# print(f'resampled audio saved as ' + resampled_audio)
