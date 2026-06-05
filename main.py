import cv2
import mediapipe as mp
import pyautogui
import math
import time

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

result_data = None

def callback(result, output_image, timestamp_ms):
    global result_data
    result_data = result

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=callback,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

screen_width, screen_height = pyautogui.size()

cap = cv2.VideoCapture(0)
cap.set(3, 960)
cap.set(4, 540)

# ----------- CURSOR SMOOTHING -----------
alpha = 0.2
prev_x, prev_y = 0, 0

# ----------- CLICK CONTROL -----------
click_threshold = 0.04
click_hold_time = 0.2

click_start = None
clicking = False

last_click_time = 0
double_click_gap = 0.3

# ----------- UTIL -----------
def dist(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

frame_timestamp = 0
prev_time = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    landmarker.detect_async(mp_image, frame_timestamp)
    frame_timestamp += 1

    results = result_data

    if results and results.hand_landmarks:
        hand = results.hand_landmarks[0]

        index_tip = hand[8]
        thumb_tip = hand[4]
        middle_tip = hand[12]

        # ----------- CURSOR (SMOOTH) -----------
        x = index_tip.x * screen_width
        y = index_tip.y * screen_height

        smooth_x = prev_x + alpha * (x - prev_x)
        smooth_y = prev_y + alpha * (y - prev_y)

        if abs(smooth_x - prev_x) > 2 or abs(smooth_y - prev_y) > 2:
            pyautogui.moveTo(smooth_x, smooth_y)

        prev_x, prev_y = smooth_x, smooth_y

        # ----------- CLICK LOGIC -----------
        pinch = dist(index_tip, thumb_tip)

        # Pinch started
        if pinch < click_threshold:
            if click_start is None:
                click_start = time.time()

            # HOLD → Drag
            elif time.time() - click_start > click_hold_time:
                if not clicking:
                    pyautogui.mouseDown()
                    clicking = True

        # Pinch released
        else:
            if click_start is not None:
                duration = time.time() - click_start

                # QUICK PINCH → Click / Double Click
                if duration < click_hold_time:
                    current_time = time.time()

                    if current_time - last_click_time < double_click_gap:
                        pyautogui.doubleClick()
                        last_click_time = 0
                    else:
                        pyautogui.click()
                        last_click_time = current_time

            click_start = None

            if clicking:
                pyautogui.mouseUp()
                clicking = False

        # ----------- SIMPLE SCROLL (OLD STYLE) -----------
        if index_tip.y < hand[6].y and middle_tip.y < hand[10].y:
            pyautogui.scroll(20)
        elif index_tip.y > hand[6].y and middle_tip.y > hand[10].y:
            pyautogui.scroll(-20)

        # ----------- VISUALS -----------
        cv2.circle(frame, (int(index_tip.x * w), int(index_tip.y * h)), 8, (0,255,0), -1)
        cv2.circle(frame, (int(thumb_tip.x * w), int(thumb_tip.y * h)), 8, (255,0,0), -1)

    # ----------- FPS -----------
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time

    cv2.putText(frame, f'FPS: {int(fps)}', (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.imshow("AI Gesture Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()