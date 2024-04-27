import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from resampleaudio import resample_audio

def resample(audio_file):
    print ("resampling audio")
    resampled_audio = resample_audio(audio_file)
    os.system("python3.12 createspectrogram.py " + resampled_audio )
    # spectrogam_file = create_spectrogram(resampled_audio)
    # print('created spectrogram file ' + spectrogam_file)

class MyHandler(FileSystemEventHandler):
    def on_created(self, event):
        if not event.is_directory:
            print(f"New audio file detected: {event.src_path}")
            resample(event.src_path)

def monitor_folder(path):
    print("monitoring folder " + path + " for sound events...")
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
    folder_path = './sounds'  # Path to the folder to monitor
    monitor_folder(folder_path)
