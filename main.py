from utils import capture_screen, tap, tap_multi
import cv2
import numpy as np
import time

area = [0, 1050, 1080, 1650] # 四角形の座標(x1, y1, x2, y2)

def detect_non_red_circles(img, area):
    """
    指定エリア内の円を検出し、赤色以外の円の座標を返す関数
    """
    x1, y1, x2, y2 = area
    roi = img[y1:y2, x1:x2].copy()
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5) # ノイズ除去
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=40,
        param1=50,
        param2=25,
        minRadius=30,     # 最小半径
        maxRadius=40      # 最大半径
    )
    non_red_circles_coords = [] # 結果格納用 (x, y, r)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 70, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 70, 50])
        upper_red2 = np.array([180, 255, 255])
        mask1 = cv2.inRange(hsv_roi, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv_roi, lower_red2, upper_red2)
        red_mask = mask1 + mask2
        for i in circles[0, :]:
            cx, cy, r = i[0], i[1], i[2]
            circle_mask = np.zeros_like(red_mask)
            cv2.circle(circle_mask, (cx, cy), int(r * 0.8), 255, -1) # 半径の80%領域で判定
            mean_val = cv2.mean(red_mask, mask=circle_mask)[0]
            if mean_val < 50:
                global_x = x1 + cx
                global_y = y1 + cy
                non_red_circles_coords.append((global_x, global_y, r))
                cv2.circle(img, (global_x, global_y), r, (0, 255, 0), 4)
                cv2.circle(img, (global_x, global_y), 2, (0, 0, 255), 3)
            else:
                global_x = x1 + cx
                global_y = y1 + cy
                cv2.circle(img, (global_x, global_y), r, (255, 0, 255), 2)
    return img, non_red_circles_coords

while True:
    img = capture_screen()
    result_img, detected_circles = detect_non_red_circles(img, area)
    length = len(detected_circles)
    if length == 0:
        break
    num = min(10, length)
    tap_multi([(x, y) for (x, y, r) in detected_circles[:num]])

print("完了")