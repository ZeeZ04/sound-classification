import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle
from tensorflow.keras import layers, models
from keras.preprocessing import image
from tensorflow.keras.models import Sequential, model_from_json
import keras
from PIL import Image
import sys



model_filename = "models/my_model_v3.keras"
model =  None
labels_file = "mylabels.txt"
alarm_categories_file = "alarm_categories.txt"

# my_categories = ['clapping', 'crying_baby', 'glass_breaking' ]
my_labels = None
alarm_categories = []
initialized = 0 

def test_it():
    print('testing')
    print(my_labels)
def load_labels_and_alarms():
    global my_labels, alarm_categories
    with open(labels_file, "rb") as myFile:
        my_labels = pickle.load(myFile)
        # test_it()
    with open(alarm_categories_file, 'r') as f:
        alarm_categories = [line.rstrip('\n') for line in f]
    # print(my_labels)
    # print(alarm_categories)



def load_model():
    global model 
    print('loading model ' + model_filename + '...')
    model = keras.models.load_model(model_filename)
    print('done')

def initialize():
    global initialized 
    load_model()
    load_labels_and_alarms()
    print('alarm categories loaded ') 
    print(alarm_categories)
    initialized = 1 

def alarm_check(sound_category):
    pred_sound = []
    pred_sound.append(sound_category)
    alarm_list = list(set(pred_sound).intersection(alarm_categories))
    alarm_text = ""
    if len(alarm_list) > 0:
        alarm_text = "generating alarm for " + alarm_list[0]
        print(alarm_text)
        #TODO replace the above with sms or email
    else:
        alarm_text = "not an alarm category"
        print(alarm_text)

    return alarm_text 


def check_sound(spectrogram_file):
      global model

      if initialized == 0 :
          initialize()
      print(spectrogram_file)
      i = 0
      #this while loop is for retrying to handle
      #the PIL unidentified error that pops up once in a while
      while(i<8):
          try:
              img = Image.open(spectrogram_file)
              img.close()
              break
          except:
              print("failed to open file")
              time.sleep(2)
              i+=1

      spectrogram = image.load_img(spectrogram_file,  target_size=(224, 224, 3))
      spectrogram = image.img_to_array(spectrogram)
      spectrogram = spectrogram.reshape(-1, 224, 224, 3)
      predictions = model.predict(spectrogram)
    #   for i, label in my_labels.items():
    #       print(f'{label}: {predictions[0][i]}')

      max_index = np.array(predictions[0]).argmax()      
      sound_category = my_labels.get(max_index)
      print("detected " + sound_category)
      alarm_text = alarm_check(sound_category)
      return sound_category + "-" + alarm_text



if __name__ == "__main__":
    print(sys.argv)
    
    if(len(sys.argv) > 1 ):
        initialize()
        check_sound(sys.argv[1])