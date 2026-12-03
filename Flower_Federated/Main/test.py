import numpy as np
from tensorflow import keras
import tensorflow.keras as keras

import numpy as np
import random
import cv2
import os
from imutils import paths
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score
import json
import tensorflow as tf
#import tensorflow_federated as tff
import tensorflow.keras as keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Activation
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Bidirectional
from tensorflow.keras.optimizers import SGD
from tensorflow.keras import backend as K
#tf.config.set_visible_devices([], 'GPU')

dirpath=r'C:\Users\Narayana\Documents\Sound recordings'

file_path = os.path.join(dirpath, f)
with contextlib.closing(wave.open(file_path,'rb')) as f:
    frames = f.getnframes()
    rate = f.getframerate()
    duration = frames / float(rate)
    if duration > 10:
        f.close()
        os.remove(file_path)
    elif maxe < duration:
        maxe=duration
        x=file_path

DATA_PATH = r"C:\Users\Narayana\Documents\Projects\Project_Phase_2\Speech_strand\Features\Federated_Chroma_CQT.json"

def load_data(data_path):

    with open(data_path, "r") as fp:
        data = json.load(fp)

    X = np.array(data["mfcc"])
    y = np.array(data["labels"])
    return X, y

x,y = load_data(DATA_PATH)

# Load the weights from the .npz file
weights = np.load(r'C:\Users\Narayana\Documents\Projects\Project_Phase_2\Speech_strand\Weights_DFF\Chroma_CQT_GRU_100_rounds_weights.npz')

model = keras.Sequential()

model.add(keras.layers.GRU(128, input_shape=(x.shape[1], x.shape[2]), return_sequences=True))
model.add(keras.layers.GRU(64))

      # dense layer
model.add(keras.layers.Dense(64, activation='relu'))
model.add(keras.layers.Dropout(0.3))

      # output layer
model.add(keras.layers.Dense(7, activation='softmax'))

optimiser = keras.optimizers.Adam(learning_rate=0.0001)
model.compile(optimizer=optimiser,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'])

# Iterate over the weights in the .npz file
for layer_name in weights:
    layer_weights = weights[layer_name]
    layer = model.get_layer(layer_name)
    layer.set_weights(layer_weights)

# Close the .npz file
weights.close()
