import cv2
import mediapipe as mp
import numpy as np
import os
import time
import webbrowser

# ---------- letter -> app mapping (EDIT to customize!) ----------
CHROME_PROFILE = "Default"   # your Chrome account profile

def open_in_chrome(url):
    """Open a website in Google Chrome using YOUR account profile."""
    cmd = f'start chrome --profile-directory="{CHROME_PROFILE}" "{url}"'
    if os.system(cmd) != 0:
        webbrowser.open(url)


APPS = {
    "C": ("Chrome",     lambda: open_in_chrome("https://www.google.com")),
    "L": ("LinkedIn",   lambda: open_in_chrome("https://www.linkedin.com")),
    "W": ("WhatsApp",   lambda: os.startfile("whatsapp://")),
    "Y": ("YouTube",    lambda: open_in_chrome("https://www.youtube.com")),
    "N": ("Notepad",    lambda: os.startfile("notepad")),
    "M": ("Calculator", lambda: os.startfile("calc")),
    "E": ("Explorer",   lambda: os.startfile("explorer")),
    "S": ("Spotify",    lambda: os.startfile("spotify://")),
    "V": ("VS Code",    lambda: os.system("code")),
    "G": ("Gmail",      lambda: open_in_chrome("https://mail.google.com")),
    "I": ("Instagram",  lambda: open_in_chrome("https://www.instagram.com")),
    "F": ("Facebook",   lambda: open_in_chrome("https://www.facebook.com")),
    # ADD MORE HERE the same way
}
# ----------------------------------------------------------------

TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "assets", "templates")
os.makedirs(TEMPLATE_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, model_complexity=0,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils


def get_landmarks(results, frame):
    lms = []
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        h, w, _ = frame.shape
        for idx, lm in enumerate(hand.landmark):
            lms.append((idx, int(lm.x * w), int(lm.y * h)))
    return lms


def fingers_up(lms):
    if len(lms) < 21:
        return []
    f = [1 if lms[4][1] > lms[3][1] else 0]
    for tip in [8, 12, 16, 20]:
        f.append(1 if lms[tip][2] < lms[tip - 2][2] else 0)
    return f


def drawing_to_image(points, size=200):
    img = np.zeros((480, 640), dtype=np.uint8)
    for i in range(1, len(points)):
        cv2.line(img, points[i - 1], points[i], 255, 12)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, x2 = max(min(xs) - 10, 0), min(max(xs) + 10, 640)
    y1, y2 = max(min(ys) - 10, 0), min(max(ys) + 10, 480)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size))


def recognize(letter_img):
    """Pixel-overlap matching with thickened strokes — forgiving of
    hand-drawing differences while still separating similar letters."""
    kernel = np.ones((15, 15), np.uint8)
    letter_thick = cv2.dilate(letter_img, kernel)
    letter_bin = (letter_thick > 127).astype(np.float32)
    best_letter, best_score = None, 0.30   # accept 30%+ overlap
    for fname in os.listdir(TEMPLATE_DIR):
        if not fname.endswith(".png"):
            continue
        template = cv2.imread(os.path.join(TEMPLATE_DIR, fname), 0)
        if template is None:
            continue
        temp_thick = cv2.dilate(template, kernel)
        temp_bin = (temp_thick > 127).astype(np.float32)
        overlap = np.sum(letter_bin * temp_bin)
        union = np.sum(np.clip(letter_bin + temp_bin, 0, 1))
        score = overlap / union if union > 0 else 0   # IoU similarity
        if score > best_score:
            best_score, best_letter = score, fname[0].upper()
    return best_letter


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(3, 640)
cap.set(4, 480)

points = []
message = "Draw with INDEX finger. 2 fingers = launch. Palm = clear."
msg_time = time.time()
last_launch = 0

while True:
    ok, frame = cap.read()
    if not ok:
        print("Camera not found!")
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    if results.multi_hand_landmarks:
        for hl in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
    lms = get_landmarks(results, frame)
    fingers = fingers_up(lms)

    if fingers == [0, 1, 0, 0, 0]:
        points.append((lms[8][1], lms[8][2]))
    elif fingers == [1, 1, 1, 1, 1] and points:
        points = []
        message, msg_time = "Cleared! Draw a new letter.", time.time()
    elif fingers == [0, 1, 1, 0, 0] and len(points) > 10:
        if time.time() - last_launch > 2:
            letter_img = drawing_to_image(points)
            letter = recognize(letter_img) if letter_img is not None else None
            if letter and letter in APPS:
                name, action = APPS[letter]
                message = f"Letter {letter} -> Opening {name}!"
                try:
                    action()
                except Exception:
                    message = f"Could not open {name} (is it installed?)"
            else:
                message = "Not recognized. Palm=clear, try again."
            msg_time = time.time()
            last_launch = time.time()
            points = []

    for i in range(1, len(points)):
        cv2.line(frame, points[i - 1], points[i], (255, 0, 255), 8)

    key = cv2.waitKey(1) & 0xFF
    if key != 255 and chr(key).upper() in APPS and len(points) > 10:
        letter_img = drawing_to_image(points)
        if letter_img is not None:
            letter = chr(key).upper()
            cv2.imwrite(os.path.join(TEMPLATE_DIR, f"{letter}.png"),
                        letter_img)
            message, msg_time = f"Saved template for {letter}!", time.time()
            points = []
    elif key == ord('q'):
        break

    if time.time() - msg_time < 3:
        cv2.putText(frame, message, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Gesture App Launcher", frame)

cap.release()
cv2.destroyAllWindows()
