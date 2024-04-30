

import librosa
import sklearn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
# get_ipython().run_line_magic('matplotlib', 'inline')
import shutil
import librosa.display
import matplotlib.image as mpimg

import pickle

base_folder = './ESC-50-master/'
df = ESCdataset = pd.read_csv(base_folder + 'meta/esc50.csv')
ESC50master = base_folder
ESC_original_audio =  base_folder +'audio/'
ESC_audio_dir =  base_folder +'sounds/'
ESC_spectrogram_dir = base_folder +'spectrograms/'


my_categories = df['category'].unique().tolist()


# my_categories = ['clapping', 'crying_baby', 'glass_breaking' ]
# my_labels = {0: 'clapping', 1: 'crying_baby', 2: 'glass_breaking'}
my_labels = dict(enumerate(my_categories))
#save the labels for reuse when using saved model to predict
with open("mylabels.txt", "wb") as myFile:
    pickle.dump(my_labels, myFile)



# my_new_labels = ()
# with open("mylabels.txt", "rb") as myFile:
#     my_new_labels = pickle.load(myFile)



def copy_esc_audio_to_sounds_folder():    
    for category in my_categories:
        cat = df[df['category'] == category]
        filenames = cat['filename']
        new_directory = ESC_audio_dir + category 
        if not os.path.exists(new_directory):
            os.makedirs(new_directory)
        original_audio_directory = ESC_original_audio
        for filename in filenames:   
            orig_file = original_audio_directory + filename
            shutil.copy2(orig_file,new_directory)        
       


copy_esc_audio_to_sounds_folder()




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

def create_pngs_from_wavs(input_path, output_path):
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    dir = os.listdir(input_path)

    for i, file in enumerate(dir):
        input_file = os.path.join(input_path, file)
        output_file = os.path.join(output_path, file.replace('.wav', '.png'))
        create_spectrogram(input_file, output_file)

    return output_path



def get_audio_path(category):
  return ESC_audio_dir + category

def get_spectrogram_path(category):
  return ESC_spectrogram_dir + category




def get_category_code(category):
    for key, value in my_labels.items():
        if category == value:
            return key

    return "category doesn't exist"



def get_category_value(code):
    for key, value in my_labels.items():
        if key == code:
            return value

    return "category code doesn't exist"


#create spectrograms for selected categories
#ensure that these categories have audio file available in sounds/category folder
# Create spectrogram images for each category
def create_spectrograms():
    for index, category in my_labels.items():
        print('creating spectrograms for ' + category)
        create_pngs_from_wavs(get_audio_path(category), get_spectrogram_path(category))



create_spectrograms()

print('done!')

