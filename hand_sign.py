import cv2 as cv
import numpy as np
from collections import deque
import mediapipe as mp
import time
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os, pyautogui


import pyautogui
pyautogui.hotkey("ctrl", "right")   # Next
pyautogui.hotkey("ctrl", "left")    # Previous
pyautogui.press("playpause")        # Play/Pause
pyautogui.press("volumemute")       # Mute 

actions = {
    "Thumb": lambda: pyautogui.press("space"),
    "Index": lambda: pyautogui.hotkey("ctrl", "right"),
    "Middle": lambda: pyautogui.hotkey("ctrl", "left"),   # Previous track
    "Ring": lambda: pyautogui.press("playpause"),         # Play/Pause
    "Pinky": lambda: pyautogui.press("volumemute")        # Mute
}
FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# ===== Finger State Management =====

finger_counters = {f: 0 for f in FINGER_NAMES}
STABLE_FRAMES = 10 
COOLDOWN_FRAMES = -30


def update_finger_states(opened_fingers):
    for f in FINGER_NAMES:
        if f in opened_fingers:
            if finger_counters[f] >= 0:
                finger_counters[f] += 1
            else:
                finger_counters[f] += 1
        else:
            finger_counters[f] = 0

        if finger_counters[f] == STABLE_FRAMES:
            perform_finger_action([f])
            finger_counters[f] = COOLDOWN_FRAMES


def perform_finger_action(opened_fingers):
    for f in opened_fingers:
        if f in actions:
            if(f == "Thumb"):
                print(f"Ngón {f} → Action chạy (Play/Pause)")
            if(f == "Index"):
                print(f"Ngón {f} → Action chạy (Next Track)")
            if(f == "Middle"):
                print(f"Ngón {f} → Action chạy (Previous Track)")
            if(f == "Ring"):
                print(f"Ngón {f} → Action chạy (Play/Pause)")
            if(f == "Pinky"):
                print(f"Ngón {f} → Action chạy (Mute/Unmute)")
            actions[f]()





# ===== Video Capture =====
cap = cv.VideoCapture(0)
cap.set(cv.CAP_PROP_FRAME_WIDTH, 1980)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    raise RuntimeError("Không mở được camera. Kiểm tra thiết bị/driver.")



FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

FINGER_ID_MAP = {
    "Index":  (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring":   (13, 14, 15, 16),
    "Pinky":  (17, 18, 19, 20)
}

def angle3(a, b, c):
    v1 = np.array([a.x - b.x, a.y - b.y, getattr(a, 'z', 0.0) - getattr(b, 'z', 0.0)], dtype=float)
    v2 = np.array([c.x - b.x, c.y - b.y, getattr(c, 'z', 0.0) - getattr(b, 'z', 0.0)], dtype=float)
    n1 = np.linalg.norm(v1) + 1e-6
    n2 = np.linalg.norm(v2) + 1e-6
    cosang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def is_finger_extended(lm, mcp, pip, dip, tip, pip_thr=160, dip_thr=160):
    ang_pip = angle3(lm[mcp], lm[pip], lm[dip])   # PIP corner
    ang_dip = angle3(lm[pip], lm[dip], lm[tip])   # DIP corner
    return (ang_pip >= pip_thr) and (ang_dip >= dip_thr)

def is_thumb_extended(lm, mcp_thr=150, ip_thr=150):
    ang_mcp = angle3(lm[1], lm[2], lm[3])
    ang_ip  = angle3(lm[2], lm[3], lm[4])
    return (ang_mcp >= mcp_thr) and (ang_ip >= ip_thr)

def detect_open_fingers_by_angle(hand_landmarks):
    lm = hand_landmarks.landmark
    open_fingers = []

    if is_thumb_extended(lm):
        open_fingers.append("Thumb")

    for name, (mcp, pip, dip, tip) in FINGER_ID_MAP.items():
        if is_finger_extended(lm, mcp, pip, dip, tip):
            open_fingers.append(name)

    return open_fingers

def detect_open_fingers(hand_landmarks, handed_label):
    lm = hand_landmarks.landmark
    open_fingers = []


    # --- Thumb ---

    if handed_label == "Right":
        if lm[TIP_IDS[0]].x > lm[PIP_IDS[0]].x:
            open_fingers.append("Thumb")
    else:  # Left hand
        if lm[TIP_IDS[0]].x < lm[PIP_IDS[0]].x:
            open_fingers.append("Thumb")


    for name, tip_id, pip_id in zip(FINGER_NAMES[1:], TIP_IDS[1:], PIP_IDS[1:]):
        if lm[tip_id].y < lm[pip_id].y:
            open_fingers.append(name)

    return open_fingers




# ===== Gesture History =====
gesture_history = deque(maxlen=12)

# ===== Mediapipe Hands =====
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ===== Utilities =====
TIP_IDS = [4, 8, 12, 16, 20]
PIP_IDS = [3, 6, 10, 14, 18]

def count_fingers(hand_landmarks):
    """
    Đếm số ngón tay mở dựa trên landmark của bàn tay.
    Hoạt động ổn định cho cả tay trái và tay phải, không phụ thuộc handed_label.
    """
    lm = hand_landmarks.landmark
    open_count = 0

    # --- Thumb ---
    wrist_x = lm[0].x
    thumb_tip_x = lm[TIP_IDS[0]].x
    if abs(thumb_tip_x - wrist_x) > 0.1:
        open_count += 1

    # --- Các ngón còn lại ---
    for tip_id, pip_id in zip(TIP_IDS[1:], PIP_IDS[1:]):
        if lm[tip_id].y < lm[pip_id].y:
            open_count += 1

    return open_count

def most_common_label(history):
    if not history:
        return "None"
    vals, counts = np.unique(history, return_counts=True)
    idx = np.argmax(counts)
    label = vals[idx]
    if counts[idx] >= 3:
        return str(label)
    return "None"


# ===== Main Loop =====
prev_time = time.time()
prev_opened = set()  # de-bounce: chỉ bắn lệnh khi 1 ngón chuyển tu trang thai "mo" moi

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv.flip(frame, 1)
    h, w = frame.shape[:2]

    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    # --- FPS ---
    curr_time = time.time()
    fps = 1.0 / (curr_time - prev_time) if curr_time > prev_time else 0.0
    prev_time = curr_time

    opened_fingers = []  # danh sach ngón dang mo (theo goc khop)

    if result.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            handed_label = handedness.classification[0].label

            # 1) Xac dinh ngón mo (robust: doc lap tay trai/phai, ngua/up)
            opened_fingers = detect_open_fingers_by_angle(hand_landmarks)

            # 2) Ve skeleton
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style()
            )

            # 3) Bounding box
            lm = hand_landmarks.landmark
            pts = np.array([[int(l.x * w), int(l.y * h)] for l in lm])
            hull = cv.convexHull(pts)
            x, y, bw, bh = cv.boundingRect(hull)
            cv.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 255), 2)

            # 4) Nhãn tay
            cv.putText(frame, f"{handed_label} hand", (x, max(30, y - 10)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            # 5) Vẽ vòng tròn giữa tip-pip như cũ (tùy thích)
            for tip_id, pip_id in zip(TIP_IDS, PIP_IDS):
                x_tip, y_tip = int(lm[tip_id].x * w), int(lm[tip_id].y * h)
                x_pip, y_pip = int(lm[pip_id].x * w), int(lm[pip_id].y * h)
                cx, cy = (x_tip + x_pip) // 2, (y_tip + y_pip) // 2
                cv.circle(frame, (cx, cy), 10, (0, 255, 0), -1)

    
    update_finger_states(opened_fingers)

    # # ===== Thực hiện lệnh (chỉ khi một ngón chuyển từ "dong" -> "mo") =====
    # opened_set = set(opened_fingers)
    # new_open = list(opened_set - prev_opened)
    # if new_open:
    #     perform_finger_action(new_open)
    # prev_opened = opened_set

    # Overlay
    cv.putText(frame, f"Opened: {', '.join(opened_fingers) if opened_fingers else 'None'}",
               (50, 100), cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv.putText(frame, f"FPS: {fps:.1f}", (50, 150),
               cv.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
    cv.putText(frame, "Press 'q' to quit", (50, 190),
               cv.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)

    cv.imshow("Hand Gesture (MediaPipe)", frame)

    # Edge view (tùy chọn)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray, 50, 150)
    cv.imshow("Edges", edges)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
