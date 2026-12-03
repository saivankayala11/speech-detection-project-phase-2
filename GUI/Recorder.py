import cv2
import pyaudio
import wave


class AudioVideoRecorder:
    def __init__(self, video_device=0, audio_format=pyaudio.paInt16, channels=1, sample_rate=44100, chunk_size=1024,
                 audio_duration=10, video_filename="output.avi", audio_filename="audio.wav"):

        self.video_device = video_device
        self.audio_format = audio_format
        self.channels = channels
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.audio_duration = audio_duration
        self.video_filename = video_filename
        self.audio_filename = audio_filename

        self.cap = None
        self.audio = None
        self.stream = None
        self.frames = []
        self.wf = None
        self.out = None
        self.recording = False

    def start_recording(self):
        # start video capture
        self.cap = cv2.VideoCapture(self.video_device)

        # start audio capture
        self.audio = pyaudio.PyAudio()
        self.stream = self.audio.open(format=self.audio_format, channels=self.channels, rate=self.sample_rate,
                                      input=True, frames_per_buffer=self.chunk_size)

        # open wave file to save audio
        self.wf = wave.open(self.audio_filename, 'wb')
        self.wf.setnchannels(self.channels)
        self.wf.setsampwidth(self.audio.get_sample_size(self.audio_format))
        self.wf.setframerate(self.sample_rate)

        # start video recording
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.out = cv2.VideoWriter(self.video_filename, fourcc, 20.0, (640, 480))

        # start recording flag
        self.recording = True

        # record audio and video
        while self.recording:
            ret, frame = self.cap.read()
            if ret:
                self.out.write(frame)
            else:
                break

            # record audio frames
            data = self.stream.read(self.chunk_size)
            self.frames.append(data)
            self.wf.writeframes(data)

     def stop_recording(self):
        if self.is_recording:
            self.is_recording = False
            self.stream.stop_stream()
            self.stream.close()
            self.audio.terminate()
            self.out.release()
            print("Recording stopped.")
        else:
            print("No recording in progress.")

    def save_file(self, video_filename=None, audio_filename=None):
        if video_filename is None:
            video_filename = self.video_filename
        if audio_filename is None:
            audio_filename = self.audio_filename

        # read video and audio files
        video = cv2.VideoCapture(video_filename)
        audio = wave.open(audio_filename, 'rb')

        # get video codec and properties
        fourcc = int(video.get(cv2.CAP_PROP_FOURCC))
        fps = video.get(cv2.CAP_PROP_FPS)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # create output file
        out_filename = f"{video_filename.split('.')[0]}_audio.avi"
        out = cv2.VideoWriter(out_filename, fourcc, fps, (width, height))

        # add audio frames to output video
        frames_per_buffer = int(self.sample_rate / self.chunk_size)
        while True:
            ret, frame = video.read()
            if ret:
                out.write(frame)
                try:
                    data = audio.readframes(frames_per_buffer)
                except:
                    break
                if data:
                    out.write(data)
                else:
                    break
            else:
                break

        # release resources
        video.release()
        audio.close()
        out.release()
