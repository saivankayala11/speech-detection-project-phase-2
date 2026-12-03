import warnings
from skimage.io import imsave
from skimage.transform import resize
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Activation
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.metrics import SparseCategoricalAccuracy
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.layers import Conv2D, BatchNormalization, MaxPool2D, Dropout, Flatten, Dense
from tensorflow.keras.models import Sequential
from PyQt5.QtGui import QIcon, QFont, QMovie
from PyQt5.QtCore import QDir, Qt, QUrl, QSize
from PyQt5.QtWidgets import *
from PyQt5.QtMultimedia import *
from PyQt5.QtMultimediaWidgets import *
from PyQt5 import QtWidgets
from PyQt5 import QtGui
from PyQt5 import QtCore
import random
from multiprocessing import Process
from moviepy.editor import VideoFileClip
import sched
import time
import sys
import pygame
import pygame.camera
from PIL import Image
import numpy as np
import os
import cv2
import tensorflow as tf
from tensorflow import keras
import openpyxl
from qtwidgets import AnimatedToggle
warnings.filterwarnings("ignore")


class VideoPlayer(QWidget):

    def __init__(self, parent=None):
        super(VideoPlayer, self).__init__(parent)

        self.mediaPlayer = QMediaPlayer(None, QMediaPlayer.VideoSurface)
        self.available_cameras = QCameraInfo.availableCameras()

        if not self.available_cameras:
            sys.exit()

        btnSize = QSize(16, 16)
        videoWidget = QVideoWidget()

        self.viewfinder = QCameraViewfinder()

        self.fileName = ''
        self.save_path = ''
        self.ad_file = r"C:\Users\sreed\VSCODE_CoDING\Project_Phase_1\Ads_Record.xlsx"
        self.timestamp = ''
        self.toggle_state = False

        openButton = QPushButton("Open Video")
        openButton.setToolTip("Open Video File")
        openButton.setStatusTip("Open Video File")
        openButton.setFixedHeight(24)
        openButton.setIconSize(btnSize)
        openButton.setFont(QFont("Noto Sans", 8))
        openButton.setIcon(QIcon.fromTheme(
            "document-open", QIcon("D:/_Qt/img/open.png")))
        openButton.clicked.connect(self.abrir)

        self.toggle = AnimatedToggle(
            checked_color="#FFB000",
            pulse_checked_color="#44FFB000"
        )

        self.toggle.toggled.connect(self.label_change)

        self.label = QLabel('Using pre-defined cases')
        self.label.setFixedHeight(16)

        self.playButton = QPushButton()
        self.playButton.setEnabled(True)
        self.playButton.setFixedHeight(24)
        self.playButton.setIconSize(btnSize)
        self.playButton.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.playButton.clicked.connect(self.play)

        self.positionSlider = QSlider(Qt.Horizontal)
        self.positionSlider.setRange(0, 0)
        self.positionSlider.sliderMoved.connect(self.setPosition)

        self.statusBar = QStatusBar()
        self.statusBar.setFont(QFont("Noto Sans", 7))
        self.statusBar.setFixedHeight(14)

        controlLayout = QHBoxLayout()
        controlLayout.setContentsMargins(0, 0, 0, 0)
        controlLayout.addWidget(openButton)
        controlLayout.addWidget(self.toggle)
        #controlLayout.addWidget(self.playButton)
        #controlLayout.addWidget(self.positionSlider)

        layout = QVBoxLayout()
        layout.addWidget(videoWidget)
        layout.addLayout(controlLayout)
        layout.addWidget(self.label)
        layout.addWidget(self.statusBar)
        self.setLayout(layout)

        self.mediaPlayer.setVideoOutput(videoWidget)
        self.mediaPlayer.stateChanged.connect(self.mediaStateChanged)
        self.mediaPlayer.positionChanged.connect(self.positionChanged)
        self.mediaPlayer.durationChanged.connect(self.durationChanged)
        self.mediaPlayer.error.connect(self.handleError)
        self.statusBar.showMessage("Ready")

        self.s = sched.scheduler(time.time, time.sleep)

    def abrir(self):
        self.fileName, _ = QFileDialog.getOpenFileName(
            self, "Open Movie", QDir.homePath())

        if self.fileName != '':
            self.mediaPlayer.setMedia(QMediaContent(
                QUrl.fromLocalFile(self.fileName)))
            self.playButton.setEnabled(True)
            self.statusBar.showMessage(self.fileName)
            p1 = Process(target=self.play())
            p2 = Process(target=self.scheduler())
            p1.start()
            p2.start()
            p1.join()
            p2.join()

    def label_change(self, state):
        self.toggle_state = state
        if state == True:
            self.label.setText('Using camera captured images')
        else:
            self.label.setText('Using pre-defined cases')

    def click_photo(self):
        self.timestamp = time.strftime("%d-%b-%Y-%H_%M_%S")
        self.save_path = 'C:/Users/sreed/VSCODE_CoDING/Project_Phase_1/Captured_images/' + \
            self.timestamp + '.jpg'
        pygame.camera.init()
        camlist = pygame.camera.list_cameras()
        if camlist:
            cam = pygame.camera.Camera(camlist[0])
            cam.start()
            time.sleep(1)
            image = cam.get_image()
            imgdata = pygame.surfarray.array3d(image)
            imgdata = imgdata.swapaxes(0, 1)
            print(imgdata.shape)
            imgdata = np.array(imgdata)
            # image_resized = resize(imgdata, (48, 48))
            imsave(self.save_path, imgdata)
            img = Image.open(self.save_path).convert('L')
            img.save(self.save_path)
        else:
            print("No camera on current device")

    def alert(self, msg):
        error = QErrorMessage(self)
        error.showMessage(msg)

    def scheduler_camera(self):
        self.s.enter(1, 1, self.click_photo)
        print('schedular_camera started')
        self.s.run()

    def scheduler(self):
        self.s.enter(10, 1, self.ad_describe)
        print('schedular started')
        self.s.run()

    def play(self):
        if self.mediaPlayer.state() == QMediaPlayer.PlayingState:
            self.mediaPlayer.pause()

        else:
            self.mediaPlayer.play()

    def mediaStateChanged(self):
        if self.mediaPlayer.state() == QMediaPlayer.PlayingState:
            self.playButton.setIcon(
                self.style().standardIcon(QStyle.SP_MediaPause))
        else:
            self.playButton.setIcon(
                self.style().standardIcon(QStyle.SP_MediaPlay))

    def positionChanged(self, position):
        self.positionSlider.setValue(position)

    def durationChanged(self, duration):
        self.positionSlider.setRange(0, duration)
        print("Total duration: ", duration)
        self.mediaPlayer.mediaStatusChanged.connect(self.predict_emotion)

    def setPosition(self, position):
        self.mediaPlayer.setPosition(position)
        print('position: ', position)

    def ad_describe(self):
        file_dir = r"C:\Users\sreed\VSCODE_CoDING\Project_Phase_1\Ads"
        ad_random = random.randint(1, 3)
        ad = file_dir + "/" + str(ad_random) + ".mp4"
        clip = VideoFileClip(ad)
        duration = clip.duration
        previous_position = self.mediaPlayer.position()
        p1 = Process(target=self.ad_play(ad))
        p2 = Process(target=self.capture_pic(
            duration, previous_position, ad_random))
        p1.start()
        p2.start()
        p1.join()
        p2.join()

    def ad_play(self, ad):
        self.mediaPlayer.setMedia(QMediaContent(QUrl.fromLocalFile(ad)))
        self.playButton.setEnabled(True)
        self.statusBar.showMessage(ad)
        self.play()

    def capture_pic(self, duration, previous_position, ad_random):
        directory = 'C:/Users/sreed/VSCODE_CoDING/Project_Phase_1/Captured_images/'
        for filename in os.listdir(directory):
            f = os.path.join(directory, filename)
            if os.path.isfile(f):
                os.remove(f)
        self.scheduler_camera()
        self.scheduler_camera()
        self.scheduler_camera()
        self.scheduler_camera()
        self.scheduler_camera()
        time.sleep(duration-12)
        self.mediaPlayer.setMedia(QMediaContent(
            QUrl.fromLocalFile(self.fileName)))
        self.playButton.setEnabled(True)
        self.statusBar.showMessage(self.fileName)
        self.mediaPlayer.setPosition(previous_position)
        self.play()

    def handleError(self):
        self.playButton.setEnabled(False)
        self.statusBar.showMessage("Error: " + self.mediaPlayer.errorString())

    def most_frequent(self, List):
        return max(set(List), key=List.count)

    def predict_emotion(self, ad_random):
        # w = AnotherWindow()
        # w.show()
        # time.sleep(5)
        tf.config.set_visible_devices([], 'GPU')
        model = keras.Sequential()

        # 1st conv layer
        model.add(keras.layers.Conv2D(
            32, (3, 3), activation='relu', input_shape=(48, 48, 1)))
        model.add(keras.layers.MaxPooling2D(
            (3, 3), strides=(2, 2), padding='same'))
        model.add(keras.layers.BatchNormalization())

        #     # 2nd conv layer
        model.add(keras.layers.Conv2D(32, (3, 3), activation='relu'))
        model.add(keras.layers.MaxPooling2D(
            (3, 3), strides=(2, 2), padding='same'))
        model.add(keras.layers.BatchNormalization())

        #     # 3rd conv layer
        model.add(keras.layers.Conv2D(32, (2, 2), activation='relu'))
        model.add(keras.layers.MaxPooling2D(
            (2, 2), strides=(2, 2), padding='same'))
        model.add(keras.layers.BatchNormalization())

        # flatten output and feed it into dense layer
        model.add(keras.layers.Flatten())
        model.add(keras.layers.Dense(64, activation='relu'))
        model.add(keras.layers.Dropout(0.3))

        # output layer
        model.add(keras.layers.Dense(7, activation='softmax'))
        model.add(keras.layers.Activation("softmax"))

        optimiser = keras.optimizers.Adam(learning_rate=0.0001)
        model.compile(optimizer=optimiser,
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])

        model.load_weights(
            r'C:\Users\sreed\VSCODE_CoDING\Project_Phase_1\my_model.h5')

        classes = {0: 'angry', 1: 'disgust', 2: 'fear',
                   3: 'happy', 4: 'neutral', 5: 'sad', 6: 'suprise'}
        if self.toggle_state == False:
            directory = 'C:/Users/sreed/VSCODE_CoDING/Project_Phase_1/Captured_images/'
            print(directory)
            inp_array = []

            for filename in os.listdir(directory):
                f = os.path.join(directory, filename)
                if os.path.isfile(f):
                    img = cv2.imread(f)
                    input_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    img = cv2.resize(input_img, (48, 48))
                    img = img.reshape(48, 48, 1)
                    inp_array.append(img)
            cv2.imwrite('demo.png', img)
            inp_array = np.array(inp_array)
            result = model.predict(inp_array)
            out = []
            emotions = ''

            for i in result:
                class_ind = np.argmax(i)
                class_name = classes[class_ind]
                out.append(class_name)
            emotion_avg = self.most_frequent(out)
            excel_ad = openpyxl.load_workbook(self.ad_file)
            ws = excel_ad.active
            for i in range(len(out)):
                if i == 0:
                    emotions = emotions + str(out[i])
                else:
                    emotions = emotions + ',' + str(out[i])
            data = (ad_random, self.timestamp, emotions, emotion_avg)
            ws.append(data)
            excel_ad.save(self.ad_file)
            # w.close()
            # w.label_2.setText("Predicted: "+str(emotion_avg))
            # w.movie.stop()
            # w.show()

        else:
            directory = 'C:/Users/sreed/VSCODE_CoDING/Project_Phase_1/Predefined_cases'
            print(directory)
            inp_array = []

            for filename in os.listdir(directory):
                f = os.path.join(directory, filename)
                if os.path.isfile(f):
                    img = cv2.imread(f)
                    img = cv2.resize(img, (48, 48))
                    img = img.reshape(48, 48, 3)
                    inp_array.append(img)
            cv2.imwrite('demo.png', img)
            inp_array = np.array(inp_array)
            result = model.predict(inp_array)
            out = []
            emotions = ''

            for i in result:
                class_ind = np.argmax(i)
                class_name = classes[class_ind]
                out.append(class_name)
            emotion_avg = self.most_frequent(out)
            excel_ad = openpyxl.load_workbook(self.ad_file)
            ws = excel_ad.active
            for i in range(len(out)):
                if i == 0:
                    emotions = emotions + str(i)
                else:
                    emotions = emotions + ',' + str(out[i])
            data = (ad_random, self.timestamp, emotions, emotion_avg)
            ws.append(data)
            excel_ad.save(self.ad_file)
            # w.close()
            # w.label_2.setText("Predicted: "+str(emotion_avg))
            # w.movie.stop()
            # w.show()


class AnotherWindow(QWidget):

    def __init__(self):
        super().__init__()
        layout = QtWidgets.QHBoxLayout()
        self.label_1 = QLabel()
        self.movie = QMovie(
            "C:/Users/sreed/VSCODE_CoDING/Project_Phase_1/130519-pg-spinner-1.gif")
        self.label_1.setMovie(self.movie)
        self.label_2 = QLabel("Predicting...")
        layout.addWidget(self.label_1)
        layout.addWidget(self.label_2)
        self.setLayout(layout)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    player = VideoPlayer()
    player.setWindowTitle("Player")
    player.resize(600, 400)
    player.show()
    sys.exit(app.exec_())
