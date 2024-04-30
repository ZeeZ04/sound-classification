#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# !pip install librosa
# !pip install tensorflow


# In[ ]:


import librosa
import sklearn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
get_ipython().run_line_magic('matplotlib', 'inline')
import shutil
import librosa.display
import tensorflow as tf
from tensorflow.keras import layers, models
from keras.preprocessing import image
import matplotlib.image as mpimg
from tensorflow.keras.models import Sequential, model_from_json
import pickle
import keras



# In[ ]:


model_folder = "./models/"
base_folder = './ESC-50-master/'
ESC50master = base_folder
ESC_original_audio =  base_folder +'audio/'
ESC_audio_dir =  base_folder +'sounds/'
ESC_spectrogram_dir = base_folder +'spectrograms/'
ESC_test_data = base_folder + 'test_data/'



# In[16]:


my_labels = ()
with open("mylabels.txt", "rb") as myFile:
    my_labels = pickle.load(myFile)


# In[ ]:


def get_audio_path(category):
  return ESC_audio_dir + category

def get_spectrogram_path(category):
  return ESC_spectrogram_dir + category


# In[ ]:


def get_category_code(category):
    for key, value in my_labels.items():
        if category == value:
            return key

    return "category doesn't exist"


# In[ ]:


def get_category_value(code):
    for key, value in my_labels.items():
        if key == code:
            return value

    return "category code doesn't exist"


# In[ ]:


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



# In[26]:


def load_spectrograms_and_sounds(category_code, category):
    spectrograms = []
    labels = []

    audio_path = get_audio_path(category)
    spectrogram_path = get_spectrogram_path(category)
    print('loading '+ str(category_code) + ' ' + category + ' - ' 
          + audio_path + ' ' +  spectrogram_path)
    for file in os.listdir(spectrogram_path):
        if file.endswith('.png'):
            spectrogram = image.load_img(os.path.join(spectrogram_path, file), target_size=(224, 224, 3))
            spectrogram = image.img_to_array(spectrogram)
            spectrograms.append(spectrogram)
            labels.append(category_code)

    return spectrograms, labels


# In[27]:


# Initialize empty lists to store spectrograms, sounds, and labels
x = []
y = []

# Load spectrograms and sounds for each category
for category_code, category in my_labels.items():
    spectrograms, labels = load_spectrograms_and_sounds(category_code, category)
    x += spectrograms
    y += labels


# In[28]:


#confirm there are 40 * (len(my_labels)) records loaded for the three categories of our choice

print (len(y), 40* len(my_labels))

x[0].shape


# In[ ]:


def show_image(spectrogram):
  plt.imshow(spectrogram)
  plt.show()


# In[ ]:


def show_images(spectrograms):
    fig, axes = plt.subplots(1, 8, figsize=(20, 20), subplot_kw={'xticks': [], 'yticks': []})

    for i, ax in enumerate(axes.flat):
        ax.imshow(spectrograms[i] / 255)



show_images(x[:8])
# show_image(x[119])


# In[ ]:


#not required. use this only to preprocess original audio files
# X, y = preprocess_audio()


# In[30]:


from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x, y, stratify=y, test_size=0.2, random_state=42)
# print(x_train)
x_train_norm = np.array(x_train) / 255
x_test_norm = np.array(x_test) / 255


y_train_encoded = to_categorical(y_train)
y_test_encoded = to_categorical(y_test)
# print(y_test[0])
# print(y_test_encoded[0])

# print(y_test[20])
# print(y_test_encoded[20])


# In[32]:


len(x_train)


# In[37]:


from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Flatten, Dense

my_model = Sequential()
my_model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)))
# my_model.add(Conv2D(32, (3, 3), activation='relu'))
my_model.add(MaxPooling2D(2, 2))
my_model.add(Conv2D(128, (3, 3), activation='relu'))
my_model.add(MaxPooling2D(2, 2))
my_model.add(Conv2D(128, (3, 3), activation='relu'))
my_model.add(MaxPooling2D(2, 2))
my_model.add(Conv2D(128, (3, 3), activation='relu'))
my_model.add(MaxPooling2D(2, 2))
my_model.add(Flatten())
my_model.add(Dense(1024, activation='relu'))
my_model.add(Dense(len(my_labels), activation='softmax'))
my_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
my_model.summary()


# In[43]:


hist = my_model.fit(x_train_norm, y_train_encoded, validation_data=(x_test_norm, y_test_encoded), batch_size=10, epochs=10)


# In[44]:


acc = hist.history['accuracy']
val_acc = hist.history['val_accuracy']
epochs = range(1, len(acc) + 1)

plt.plot(epochs, acc, '-', label='Training Accuracy')
plt.plot(epochs, val_acc, ':', label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.plot()


# In[ ]:


# create_spectrogram(ESC_test_data + "test1-aeroplane.wav",
#                    ESC_test_data+  "test1-aeroplane.png")

# x = image.load_img(ESC_test_data + "test1-aeroplane.png", target_size=(224, 224))
# plt.xticks([])
# plt.yticks([])
# plt.imshow(x)


# In[ ]:


def get_spectrogram_for_prediction_from_wav_file(audio_file):
    audio_file_name = os.path.basename(audio_file)
    split_tup = os.path.splitext(audio_file_name)
    file_name = split_tup[0]
    file_extension = split_tup[1]
    spectrogram_file = ESC_test_data + file_name + ".png"
    create_spectrogram(audio_file, spectrogram_file)
    spectrogram = image.load_img(spectrogram_file,  target_size=(224, 224, 3))
    spectrogram = image.img_to_array(spectrogram)
    spectrogram = spectrogram.reshape(-1, 224, 224, 3)
    return spectrogram


# In[45]:


my_model.save( model_folder + "my_model_v3.keras")

# serialize model to JSON
model_json = my_model.to_json()
model_filename = model_folder + "model_v3.json"
model_weights_filename = model_folder + "model_v3.weights.h5"


with open(model_filename, "w") as json_file:
    json_file.write(model_json)
# serialize weights to HDF5
my_model.save_weights(model_weights_filename)
print("Saved model to disk")


# In[ ]:


# filename = model_folder + 'model_v2.pkl'
# pickle.dump(my_model, open(filename, 'wb'))


# In[ ]:


# # load json and create model
# json_file = open(model_filename, 'r')
# loaded_model_json = json_file.read()
# json_file.close()
# loaded_model = model_from_json(loaded_model_json)
# # load weights into new model
# loaded_model.load_weights(model_weights_filename)
# print("Loaded model from disk")


# In[ ]:


model = keras.models.load_model(model_folder + "my_model_v3.keras")


# In[50]:


spectrogram = get_spectrogram_for_prediction_from_wav_file(ESC_test_data + "crow.wav")
predictions = model.predict(spectrogram)
max_index = np.array(predictions[0]).argmax()
print("prediction " + my_labels.get(max_index))

# for key, value in my_labels.items():
#     print(f'{value}: {predictions[0][key]}')







# In[ ]:




