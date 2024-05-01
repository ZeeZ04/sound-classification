#install latest python from https://www.python.org/downloads/ 

#Install portaudio
brew install portaudio
#Link portaudio
brew link portaudio
#Copy the path where portaudio was installed (use it in the next step)
brew --prefix portaudio
#Create .pydistutils.cfg in your home directory
sudo nano $HOME/.pydistutils.cfg
#then paste the following

[build_ext]
include_dirs=<PATH FROM STEP 3>/include/
library_dirs=<PATH FROM STEP 3>/lib/

brew install soundfile

pip3.12 install -r requirements. txt

#run to run all in one. parameter at the end is the sound threshold to start recording

python3.12 audio_capture_detect_alarm.py 20 

source <ml_env>/bin/activate

#to open jupyter notebook run 
python3.12 -m jupyter notebook

#to prep data for model training run. ensure you have unzipped ESC-50-master.zip
#download ESC-50-master.zip from here https://github.com/karolpiczak/ESC-50 

python3.12 prepare_data.py 

#to train model run 
python3.12 train_model.py model_v4


#to create requirements.txt
pip install pipreqs
pipreqs /path/to/project

#github integration
$ ssh-keygen -o -a 100 -t ed25519 -f ~/.ssh/mykey
$ ssh-agent -s
$ ssh-add ~\.ssh\mykey
~/.ssh/mykey.pub copy to github.com 

#references
https://github.com/karolpiczak/ESC-50
https://github.com/sweat0198/audio_classification_CNN_ESC-50/blob/master/esc-50-keras.ipynb
