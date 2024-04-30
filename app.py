import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle
from tensorflow.keras import layers, models
from keras.preprocessing import image
from tensorflow.keras.models import Sequential, model_from_json
import keras
from predict_sound_category import check_sound 

app = Flask(__name__)
# model = pickle.load(open('model/finalized_model.sav', 'rb'))
spectrogram_folder = r'/Users/admin/develop/audio_capture/spectrograms/'

def get_spectrogram_for_prediction(spectrogram_file):
  # spectrogram_file = 'spectrograms/'+  filename + ".png"
  print(spectrogram_file)
  spectrogram = image.load_img(spectrogram_file,  target_size=(224, 224, 3))
  spectrogram = image.img_to_array(spectrogram)
  spectrogram = spectrogram.reshape(-1, 224, 224, 3)
  return spectrogram

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict',methods=['POST'])

def predict():
    '''
    For rendering results on HTML GUI
    '''

    form_values = [ str(x) for x in request.form.values()]
    # final_features = [np.array(int_features)]
    spectrogram = form_values[0]
    output = check_sound(spectrogram)

    return render_template('index.html', prediction_text='Sound prediction - {}'.format(output))


@app.route('/predict_api',methods=['POST'])
def predict_api():
    '''
    For direct API calls trought request
    '''
    data = request.get_json(force=True)
    spectrogram = data["sound"]
    output = check_sound(spectrogram)
    return jsonify(output)

if __name__ == "__main__":
    app.run(debug=True)
