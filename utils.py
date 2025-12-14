import subprocess
import cv2
import numpy as np

ADB_PATH = 'scrcpy/adb.exe'

def capture_screen():
    result = subprocess.run(
        [ADB_PATH, 'exec-out', 'screencap', '-p'],
        stdout=subprocess.PIPE
    )
    img = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def tap(x, y):
    subprocess.run([ADB_PATH, 'shell', 'input', 'tap', str(x), str(y)])