import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle
from tensorflow.keras import layers, models
from keras.preprocessing import image
from tensorflow.keras.models import Sequential, model_from_json
import keras


app = Flask(__name__)
# model = pickle.load(open('model/finalized_model.sav', 'rb'))
model = keras.models.load_model("model/my_model_v1.keras")
filename = "sample1"
my_categories = ['clapping', 'crying_baby', 'glass_breaking' ]

def get_spectrogram_for_prediction(filename):
  spectrogram_file = 'spectrograms/'+  filename + ".png"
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
    spectrogram = get_spectrogram_for_prediction(form_values[0])
    predictions = model.predict(spectrogram)
    output = ''
    max_index = np.array(predictions[0]).argmax()
    print(my_categories[max_index])
    # for i, label in enumerate(my_categories):
    #     output += f'{label}: {predictions[0][i]}\n'
    #     print(f'{label}: {predictions[0][i]}')

    output = my_categories[max_index]

    return render_template('index.html', prediction_text='Sound prediction - {}'.format(output))


@app.route('/predict_api',methods=['POST'])
def predict_api():
    '''
    For direct API calls trought request
    '''
    data = request.get_json(force=True)
    sound = data["sound"]
    spectrogram = get_spectrogram_for_prediction(sound)
    predictions = model.predict(spectrogram)
    max_index = np.array(predictions[0]).argmax()
    print(my_categories[max_index])
    print(data)
    output = my_categories[max_index]
    return jsonify(output)

if __name__ == "__main__":
    app.run(debug=True)
