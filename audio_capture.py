import pyaudio
import math
import struct
import wave
import time
import os
from datetime import datetime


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
                data = self.stream.read(chunk)
                if self.rms(data) >= Threshold: end = time.time() + TIMEOUT_LENGTH

                current = time.time()
                rec.append(data)
            except:
                print("over flow error")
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
        print('Returning to listening')



    def listen(self):
        print('Listening beginning')
        while True:
            try:
                input = self.stream.read(chunk)
                rms_val = self.rms(input)
                # print("audio level:" + str(rms_val))
                if rms_val > Threshold:
                    print("audio level:" + str(rms_val))
                    self.record()
            except KeyboardInterrupt:
                system.exit()
            except:
                print('over flow error...starting over...')
                break


        start_listening()

def start_listening():
    a = Recorder()
    a.listen()

if __name__ == "__main__":
    start_listening()
