import pyaudio
import math
import struct
import wave
import time
import os
from datetime import datetime
from resampleaudio import resample_audio
from predict_sound_category import check_sound 
import sys, signal

#adjust this value to set the threshold to start recording
Threshold = 50

SHORT_NORMALIZE = (1.0/32768.0)
chunk = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
swidth = 2

TIMEOUT_LENGTH = 5


f_name_directory = r'/Users/admin/develop/audio_capture/sounds'
spectrogram_folder = r'/Users/admin/develop/audio_capture/spectrograms/'

def signal_handler(signal, frame):
    print("\nprogram exiting gracefully")
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

def predict_sound(audio_file):
    audio_file_name = os.path.basename(audio_file)
    split_tup = os.path.splitext(audio_file_name)
    file_name = split_tup[0]
    file_extension = split_tup[1]
    spectrogam_file = spectrogram_folder + file_name + ".png"
    check_sound(spectrogam_file) 
    
class Recorder:

    @staticmethod
    def rms(frame):
        count = len(frame) / swidth
        format = "%dh" % (count)
        shorts = struct.unpack(format, frame)

        sum_squares = 0.0
        for sample in shorts:
            n = sample * SHORT_NORMALIZE
            sum_squares += n * n
        rms = math.pow(sum_squares / count, 0.5)

        return rms * 1000

    def __init__(self):
        self.p = pyaudio.PyAudio()
        default_device = self.p.get_default_input_device_info()
        RATE = int(default_device['defaultSampleRate'])
        print("device " + default_device['name'] + " at " + str(RATE) )        
               
        self.stream = self.p.open(format=FORMAT,
                                  channels=CHANNELS,
                                  rate=RATE,
                                  input=True,
                                  output=True,
                                  frames_per_buffer=chunk)

    def record(self):
        print('Noise detected, recording beginning')
        rec = []
        current = time.time()
        end = time.time() + TIMEOUT_LENGTH

        while current <= end:

            try:
                data = self.stream.read(chunk, exception_on_overflow=False)
                if self.rms(data) >= Threshold: end = time.time() + TIMEOUT_LENGTH

                current = time.time()
                rec.append(data)
            except Exception as e:
                print(e)
                break

        self.write(b''.join(rec))

    def write(self, recording):
        n_files = len(os.listdir(f_name_directory))

        base_filename = 'sound.wav'
        timestamp = datetime.now().strftime('%Y%m%d%H%M')
        new_filename = f"{base_filename.split('.')[0]}_{timestamp}.{base_filename.split('.')[-1]}"

        filename = os.path.join(f_name_directory, new_filename )

        wf = wave.open(filename, 'wb')
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(self.p.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(recording)
        wf.close()
        print('Written to file: {}'.format(filename))
        resampled_audio = resample_audio(filename)
        os.system("python3.12 createspectrogram.py " + resampled_audio )
        predict_sound(resampled_audio)
        print('Returning to listening')



    def listen(self):
        print('Listening beginning with at a threshold ' + str(Threshold) )
        print('adjust mic sensitivity if required in your OS') 
        while True:
            try:
                input = self.stream.read(chunk, exception_on_overflow=False)
                rms_val = self.rms(input)
                # print("audio level:" + str(rms_val))
                if rms_val > Threshold:
                    print("audio level:" + str(rms_val))
                    self.record()      
            except Exception as e:
                print(e)                
                break
        

def start_listening():
    a = Recorder()
    a.listen()

if __name__ == "__main__":
    if(len(sys.argv) > 1 ):
        Threshold = int(sys.argv[1])
    start_listening()
