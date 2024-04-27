import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle
from tensorflow.keras import layers, models
from keras.preprocessing import image
from tensorflow.keras.models import Sequential, model_from_json
import keras

print ('loading model')
model = keras.models.load_model("model/my_model_v1.keras")
my_categories = ['clapping', 'crying_baby', 'glass_breaking' ]
alarm_categories = ['clapping']

from PIL import Image

def alarm_check(sound_category):
    pred_sound = []
    pred_sound.append(sound_category)
    alarm_list = list(set(pred_sound).intersection(alarm_categories))
    if len(alarm_list) > 0:
        print("generating alarm for " + alarm_list[0])
        #TODO replace the above with sms or email
    else:
        print("detected sound but not an alarm category")


def check_sound(spectrogram_file):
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
      for i, label in enumerate(my_categories):
          print(f'{label}: {predictions[0][i]}')
      max_index = np.array(predictions[0]).argmax()
      print(my_categories[max_index])
      sound_category = my_categories[max_index]
      print("detected " + sound_category)
      alarm_check(sound_category)

class MyHandler(FileSystemEventHandler):
    def on_created(self, event):
        if not event.is_directory:
            print(f"New spectrogram file detected: {event.src_path}")
            check_sound(event.src_path)

def monitor_folder(path):
    print("monitoring folder " + path + " for spectrograms...")
    event_handler = MyHandler()
    observer = Observer()
    observer.schedule(event_handler, path, recursive=False)
    observer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    folder_path = './spectrograms'  # Path to the folder to monitor
    monitor_folder(folder_path)
