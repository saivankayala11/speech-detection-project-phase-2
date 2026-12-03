import webview
import time
from Recorder import AudioVideoRecorder as av

def custom_logic(window):
    window.toggle_fullscreen()
    time.sleep(5)
    window.evaluate_js('alert("Monitoring")')
    time.sleep(2)
    flag = True
    count = 0
    while (flag):
        trig = True
        window.evaluate_js(
            """var relatedVideos = document.querySelector('.ytp-ad-player-overlay-instream-info');""")
        out = window.evaluate_js("""relatedVideos""")
        if out == {}:
            count+=1
            if count == 1:
                print('Ad Detected --> Starting Recording')
                av().start_recording()
                print('Started Recording')
            else:
                while(trig):
                    window.evaluate_js(
            """var relatedVideos = document.querySelector('.ytp-ad-player-overlay-instream-info');""")
                    out = window.evaluate_js("""relatedVideos""")
                    print(out)
                    if out!={}:
                        print('Ad Ended --> Stopping Recording')
                        time.sleep(1)
                        av().stop_recording()
                        print('Stopped Recording')
                        print('Saving File....')
                        av().save_file()
                        print('File Saved!!')
                        trig = False
                    else:
                        pass
        else:
            print('No Ad Detected')

window = webview.create_window(
    'Ads Emotion Monitoring System', 'http://www.youtube.com')
webview.start(custom_logic, window)
