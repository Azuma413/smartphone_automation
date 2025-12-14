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
    return img

def tap(x, y):
    subprocess.run([ADB_PATH, 'shell', 'input', 'tap', str(x), str(y)])

def tap_multi(coordinates):
    """
    複数の座標リスト [(x1, y1), (x2, y2), ...] を受け取り、
    1回のADBコマンドで連続タップします。
    """
    if not coordinates:
        return
    # コマンドを作成: "input tap x1 y1 && input tap x2 y2 && ..."
    # && でつなぐことで、順番に実行されます。
    cmd_list = [f"input tap {int(x)} {int(y)}" for x, y in coordinates]
    combined_cmd = " && ".join(cmd_list)
    subprocess.run([ADB_PATH, 'shell', combined_cmd])