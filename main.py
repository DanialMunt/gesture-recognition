# Python Utils
import copy
import csv
import itertools
import json
import math
import socket
import time
from deprecated import deprecated

# cvzone
import cvzone
from cvzone.HandTrackingModule import HandDetector
import cv2

# Mediapipe
import numpy as np

# Project Packages
from utils import CvFpsCalc
from model import LandmarkClassifier

# Global variable
prevLmList = []
lmCount = 0

lmToTest = []
lmToTestCount = 0
handToTest = []
tempDataToTest = []
lmToTestLandmarkIndex = 0
xModifier = 0
yModifier = 0
zModifier = 0
modifierMode = 'plus'

# distance poly fit (pixels -> cm)
x = [300, 245, 200, 170, 145, 130, 112, 103, 93, 87, 80, 75, 70, 67, 62, 59, 57]
y = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
coff = np.polyfit(x, y, 2)

cleanImg = []
img = []

# left/right payload for your legacy JSON
data = {"left": {}, "right": {}}

# Camera Settings
width, height = 1280, 720


def now_ms() -> int:
    return int(time.time() * 1000)


def send_simple(sock, addr, label: str, conf: float):
    """
    NEW: send a minimal JSON payload for the Unity test harness.
    """
    payload = {"label": label, "conf": float(conf), "ts": now_ms()}
    msg = json.dumps(payload).encode("utf-8")
    sock.sendto(msg, addr)
    # console CSV (easy to grep later)
    print(f"LOG_PY,{payload['ts']},{label},{conf:.4f}")


@deprecated("It is not used in any case")
def modify_lmToTest():
    global lmToTestLandmarkIndex, tempDataToTest, handToTest, modifierMode
    global xModifier, yModifier, zModifier, cleanImg, img, data

    tempDataToTest = []
    tempImg = cleanImg
    number = -1

    key = cv2.waitKey(1)
    if key != -1:
        img = cleanImg

        number = -1
        if 48 <= key <= 57:  # number 0 - 9
            number = key - 48
            logging_modifier_csv(number, handToTest)

        if key == 93:
            lmToTestLandmarkIndex += 1
        elif key == 91:
            lmToTestLandmarkIndex -= 1

        if key == 97:   # a
            xModifier += 1; lmToTest[lmToTestLandmarkIndex][0] += 1
        if key == 115:  # s
            yModifier += 1; lmToTest[lmToTestLandmarkIndex][1] += 1
        if key == 100:  # d
            zModifier += 1; lmToTest[lmToTestLandmarkIndex][2] += 1
        if key == 122:  # z
            xModifier -= 1; lmToTest[lmToTestLandmarkIndex][0] -= 1
        if key == 120:  # x
            yModifier -= 1; lmToTest[lmToTestLandmarkIndex][1] -= 1
        if key == 99:   # c
            zModifier -= 1; lmToTest[lmToTestLandmarkIndex][2] -= 1

        # draw modifier info
        for lm in lmToTest:
            tempDataToTest.extend([lm[0], height - lm[1], lm[2]])
            data['right']['lmList'] = str(tempDataToTest)

    if lmToTest:
        cv2.putText(img, f"lmList[{lmToTestLandmarkIndex}] "
                         f"x:{lmToTest[lmToTestLandmarkIndex][0]} "
                         f"y:{lmToTest[lmToTestLandmarkIndex][1]} "
                         f"z:{lmToTest[lmToTestLandmarkIndex][2]}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1, cv2.LINE_AA)

    cv2.imshow("Image", img)


def main():
    global img, lmToTest, lmToTestCount, cleanImg, data

    isRecording = 1

    # Webcam
    cap = cv2.VideoCapture(0)
    cap.set(3, width)
    cap.set(4, height)
    webcamCount = 0

    # Hand Detector
    detector = HandDetector(maxHands=2, detectionCon=0.8)

    # Legacy UDP (kept as-is)
    sock_legacy = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    legacy_addr = ("127.0.0.1", 5052)

    # NEW simple UDP for harness
    sock_simple = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    simple_addr = ("127.0.0.1", 5053)

    # FPS Measurement
    cvFpsCalc = CvFpsCalc(buffer_len=10)

    # Model load
    landmark_classifier = LandmarkClassifier()

    # Read labels
    with open('model/landmark_classifier/landmark_label.csv', encoding='utf-8-sig') as f:
        landmark_classifier_label = [row[0] for row in csv.reader(f)]

    mode = 0

    while cap:
        fps = cvFpsCalc.get()

        key = cv2.waitKey(10)
        if key == 27:  # ESC
            break

        number, mode = select_mode(key, mode)

        # frame
        success, img = cap.read()
        if not success:
            continue

        # Hands
        hands, img = detector.findHands(img)
        data = {"left": {}, "right": {}}  # reset per frame

        # Per-hand predictions we’ll later pick from
        left_pred = None   # (label, conf)
        right_pred = None  # (label, conf)

        if hands:
            # up to two hands
            for hand in hands[:2]:
                # build legacy payload (lmList/type/distance)
                data = get_landmark(hand, mode)

                # pre-process for classifier
                pre_processed = pre_process_landmark(hand)

                # inference (index, conf, _)
                idx, conf, _ = landmark_classifier.predict(pre_processed)
                label_str = landmark_classifier_label[idx]
                draw_hand_info(img, hand, label_str)

                if hand['type'] == 'Left':
                    data['left']['gesture'] = label_str
                    left_pred = (label_str, conf)
                else:
                    data['right']['gesture'] = label_str
                    right_pred = (label_str, conf)

                # optional CSV logging to dataset files
                if mode == 1:
                    logging_csv(number, mode, pre_processed)
                elif mode == 3:
                    logging_modifier_csv(number, hand)

        else:
            data['left'] = {}
            data['right'] = {}

        # ---- SENDS ----
        # 1) Legacy JSON to existing Unity receiver (unchanged)
        jsonData = json.dumps(data)
        sock_legacy.sendto(str.encode(str(jsonData)), legacy_addr)

        # 2) Minimal JSON for the new harness (choose best current label)
        # preference: right hand > left hand; otherwise whichever exists
        chosen = None
        if right_pred and left_pred:
            # choose the one with higher confidence
            chosen = right_pred if right_pred[1] >= left_pred[1] else left_pred
        else:
            chosen = right_pred or left_pred or ("None", 0.0)

        send_simple(sock_simple, simple_addr, chosen[0], chosen[1])

        # ---- UI & window ----
        img = cv2.resize(img, (0, 0), None, 0.5, 0.5)
        draw_info(img, fps, mode, number)
        cv2.imshow("Image", img)

    # cleanup
    cap.release()
    cv2.destroyAllWindows()


# Get the landmark of the hand (legacy payload builder)
def get_landmark(hand, mode):
    global data

    if hand['type'] == 'Left':
        tempData = []
        lmList = hand['lmList']
        distance = get_distance(hand)
        for lm in lmList:
            tempData.extend([lm[0], height - lm[1], lm[2]])
        data['left']['lmList'] = str(tempData)
        data['left']['type'] = hand['type']
        data['left']['distance'] = distance
    else:
        tempData = []
        lmList = hand['lmList']
        distance = get_distance(hand)
        for lm in lmList:
            tempData.extend([lm[0], height - lm[1], lm[2]])
        data['right']['lmList'] = str(tempData)
        data['right']['type'] = hand['type']
        data['right']['distance'] = distance
    return data


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list['lmList'])

    # Convert to relative coordinates
    base_x, base_y, base_z = 0, 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y, base_z = landmark_point[0], landmark_point[1], landmark_point[2]
        temp_landmark_list[index][0] -= base_x
        temp_landmark_list[index][1] -= base_y
        temp_landmark_list[index][2] -= base_z

    # to 1D
    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))

    # normalize
    max_value = max(list(map(abs, temp_landmark_list))) or 1.0

    def normalize_(n): return n / max_value
    temp_landmark_list = list(map(normalize_, temp_landmark_list))
    return temp_landmark_list


def draw_hand_info(img, hand, hand_gesture):
    x, y, w, h = hand['bbox']
    cv2.putText(img, hand_gesture, (x, y - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 1, cv2.LINE_AA)


def draw_info(img, fps, mode, number):
    cv2.putText(img, "FPS:" + str(fps), (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, "FPS:" + str(fps), (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255, 255, 255), 2, cv2.LINE_AA)

    mode_info = ['Logging landmark point', 'Testing one landmark', 'Testing landmark no modifier']
    if mode in (1, 2, 3):
        cv2.putText(img, "MODE: " + mode_info[mode - 1], (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if 0 <= number <= 9:
            cv2.putText(img, "Record landmark point :" + str(number), (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def select_mode(key, mode):
    number = -1
    if 48 <= key <= 57:  # 0-9
        number = key - 48
    if key == 110:  # n
        mode = 0
    if key == 114:  # r
        mode = 1
    if key == 116:  # t
        mode = 2
    if key == 121:  # y
        mode = 3
    return number, mode


def logging_modifier_csv(number, handToTest):
    pre_processed_landmark = pre_process_landmark(handToTest)
    if 0 <= number <= 9:
        csv_path = 'model/landmark_classifier/landmark_modifier.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *pre_processed_landmark])
    return


def logging_csv(number, mode, landmark_list):
    if mode == 1 and (0 <= number <= 9):
        csv_path = 'model/landmark_classifier/landmark.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *landmark_list])
    return


def get_distance(hand):
    global img, x, y
    lmList = hand['lmList']
    x, y, w, h = hand['bbox']
    x1, y1, z1 = lmList[5]
    x2, y2, z2 = lmList[17]
    distance = int(math.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2))
    A, B, C = coff
    distanceCM = A * distance ** 2 + B * distance + C
    cv2.putText(img, f'{int(distanceCM)} cm', (x + 150, y - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 1, cv2.LINE_AA)
    return distanceCM


if __name__ == '__main__':
    main()
