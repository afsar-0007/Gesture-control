import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# MediaPipe setup
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)
mpDraw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0)

screen_w, screen_h = pyautogui.size()

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, c = img.shape

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lmList = []

            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append((cx, cy))

            if len(lmList) != 0:

                # Important fingers
                x1, y1 = lmList[8]   # index
                x2, y2 = lmList[12]  # middle
                x_thumb, y_thumb = lmList[4]

                # Draw points
                cv2.circle(img, (x1, y1), 8, (255, 0, 0), cv2.FILLED)
                cv2.circle(img, (x2, y2), 8, (0, 255, 0), cv2.FILLED)

                # Distance calculations
                dist_index_thumb = np.hypot(x1 - x_thumb, y1 - y_thumb)
                dist_index_middle = np.hypot(x1 - x2, y1 - y2)

                # 🔊 Volume Control
                if dist_index_thumb < 40:
                    pyautogui.press("volumedown")
                elif dist_index_thumb > 120:
                    pyautogui.press("volumeup")

                # 🖱️ Mouse Movement (Index finger)
                screen_x = np.interp(x1, [0, w], [0, screen_w])
                screen_y = np.interp(y1, [0, h], [0, screen_h])
                pyautogui.moveTo(screen_x, screen_y)

                # 👆 Click (Index + Middle close)
                if dist_index_middle < 30:
                    pyautogui.click()
                    cv2.putText(img, "CLICK", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # ✌️ Scroll gesture
                if dist_index_middle > 80:
                    pyautogui.scroll(20)

                # ✋ Pause (open palm)
                if dist_index_thumb > 200:
                    cv2.putText(img, "PAUSE", (50, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

    cv2.imshow("Gesture Control System", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()