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

model = keras.models.load_model("model/my_model_v1.keras")
my_categories = ['clapping', 'crying_baby', 'glass_breaking' ]
alarm_categories = ['crying_baby']

def alarm_check(sound_category):
    alarm_list = list(set(my_categories).intersection(alarm_categories))
    for x in alarm_list:
        print("generating alarm for " + x)
        #TODO replace the above with sms or email

def check_sound(spectrogram_file):
      spectrogram = image.load_img(spectrogram_file,  target_size=(224, 224, 3))
      spectrogram = image.img_to_array(spectrogram)
      spectrogram = spectrogram.reshape(-1, 224, 224, 3)
      predictions = model.predict(spectrogram)
      max_index = np.array(predictions[0]).argmax()
      print(my_categories[max_index])
      sound_category = my_categories[max_index]
      print("detected " + sound_category)
      alarm_check(sound_category)

class MyHandler(FileSystemEventHandler):
    def on_created(self, event):
        if not event.is_directory:
            print(f"New file added: {event.src_path}")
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
    folder_path = './monitored_folder'  # Path to the folder to monitor
    monitor_folder(folder_path)
