import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import pyttsx3
import os
import time
import json
import threading
from queue import Queue
from PIL import Image, ImageDraw, ImageFont


def detect_rps_gesture(lm_list, hand_type):
    """
    Primary rock-paper-scissors layer based on finger state.
    Ported from rps_cv.py and used before the CNN model.
    """
    fingers = []

    # Thumb detection (depends on left/right hand)
    if hand_type == "Right":
        fingers.append(1 if lm_list[4][1] < lm_list[3][1] else 0)
    else:
        fingers.append(1 if lm_list[4][1] > lm_list[3][1] else 0)

    # Other fingers
    tip_ids = [8, 12, 16, 20]
    for tip in tip_ids:
        fingers.append(1 if lm_list[tip][2] < lm_list[tip - 2][2] else 0)

    total = sum(fingers)

    if total == 0:
        return "rock"
    elif total == 5:
        return "paper"
    elif fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
        return "scissors"
    else:
        return "unknown"

"""  REMOVE THIS FOR GETTING MAIN MODEL OUTPUT
def format_model_output(pred: np.ndarray, labels: list[str], top_k: int = 3) -> str:
   #model output

    # PREDICTION: PAPER
    # MODEL: paper 92% | rock 5% | scissors 3%
 
    if pred is None:
        return ""
    pred = np.asarray(pred).reshape(-1)
    if pred.size == 0:
        return ""

    k = int(max(1, min(top_k, pred.size)))
    top_idx = np.argsort(pred)[-k:][::-1]

    parts = []
    for i in top_idx:
        label = labels[int(i)] if 0 <= int(i) < len(labels) else str(int(i))
        pct = int(float(pred[int(i)]) * 100)
        parts.append(f"{label} {pct}%")
    return "MODEL: " + " | ".join(parts)
"""

# Load trained model (secondary, trainable layer for extra classes)
# Default: model trained by train_model.py
model_path = 'model/sign_model.h5'
if not os.path.exists(model_path):
    # Try alternative models
    if os.path.exists('model/rps_transfer_learning.h5'):
        model_path = 'model/rps_transfer_learning.h5'
    elif os.path.exists('model/rps_vgg16.h5'):
        model_path = 'model/rps_vgg16.h5'
        print("Warning: Using base MobileNetV2 model. For best results, fine-tune it first!")

model = load_model(model_path)
print(f"Loaded model: {model_path}")

# Get labels from saved class indices (preferred), otherwise from folder names
if os.path.exists('model/class_indices.json'):
    with open('model/class_indices.json', 'r') as f:
        class_indices = json.load(f)
    # class_indices is stored as {"0": "nothing", "1": "paper", ...}
    # so keys are indices and values are class names.
    idx_to_class = {int(k): v for k, v in class_indices.items()}
    label_map = [idx_to_class[i] for i in range(len(idx_to_class))]
else:
    label_map = sorted(os.listdir('dataset'))

num_classes = len(label_map)

# Setup TTS (optional)
engine = pyttsx3.init()

# Background speaker thread so UI does not freeze
_speak_queue: "Queue[str | None]" = Queue()
_speaker_running = True


def _speaker_loop():
    while True:
        text = _speak_queue.get()
        if text is None:
            break
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception:
            # Ignore TTS errors to avoid crashing UI
            pass


_speaker_thread = threading.Thread(target=_speaker_loop, daemon=True)
_speaker_thread.start()


# MediaPipe hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0)

IMG_SIZE = 64
prediction = ""
last_confidence = 0.0  # confidence for current prediction
last_model_output = ""  # formatted model output summary (top-k)
speaking_mode = False  # when True, speak predictions
last_spoken_prediction = ""
last_speak_time = 0.0

# Try to load Montserrat Thin; fall back to default OpenCV font if missing
MONTSERRAT_PATH = "Montserrat-Thin.ttf"  # place the TTF file next to this script
try:
    FONT_MAIN = ImageFont.truetype(MONTSERRAT_PATH, 32)
    FONT_SMALL = ImageFont.truetype(MONTSERRAT_PATH, 18)
except OSError:
    FONT_MAIN = None
    FONT_SMALL = None

while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    h, w, _ = frame.shape

    rps_prediction = "unknown"

    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                              results.multi_handedness):
            hand_type = handedness.classification[0].label

            # Build landmark list for RPS logic and get bounding box
            lm_list = []
            x_coords, y_coords = [], []
            for idx, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((idx, cx, cy))
                x_coords.append(cx)
                y_coords.append(cy)

            if not lm_list:
                continue

            # Primary layer: rock-paper-scissors from landmarks
            rps_prediction = detect_rps_gesture(lm_list, hand_type)

            # Draw landmarks in minimalist violet/blue style:
            # violet lines and blue circles
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(194, 194, 194), thickness=2, circle_radius=2),   # violet lines
                mp_draw.DrawingSpec(color=(194, 194, 194), thickness=1, circle_radius=2),  # blue joints
            )

            # Bounding box of hand (from landmark coords)
            x_min, x_max = max(min(x_coords), 0), min(max(x_coords), w)
            y_min, y_max = max(min(y_coords), 0), min(max(y_coords), h)

            # Add padding to the crop
            offset = 20
            x1, y1 = max(0, x_min - offset), max(0, y_min - offset)
            x2, y2 = min(w, x_max + offset), min(h, y_max + offset)

            hand_img = frame[y1:y2, x1:x2]
            if hand_img.size == 0:
                continue

            try:
                hand_img = cv2.resize(hand_img, (IMG_SIZE, IMG_SIZE))
            except Exception:
                continue

            # Secondary layer: CNN model for additional / future classes
            model_prediction = ""
            try:
                input_img = np.expand_dims(hand_img / 255.0, axis=0)
                pred = model.predict(input_img)[0]
                class_idx = np.argmax(pred)
                confidence = float(pred[class_idx])
                model_prediction = label_map[class_idx]
                last_confidence = confidence
                last_model_output = format_model_output(pred, label_map, top_k=3)
                print("Model probs:", pred, "->", model_prediction, confidence)
            except Exception as e:
                print(f"Model prediction error: {e}")
                last_model_output = ""

            # Choose final prediction:
            # - If RPS gesture detected, use it as primary
            # - Otherwise, fall back to model prediction
            if rps_prediction in ["rock", "paper", "scissors"]:
                prediction = rps_prediction
            else:
                prediction = model_prediction

            # Use a single, clean UI font
            ui_font = cv2.FONT_HERSHEY_SIMPLEX  # OpenCV sans-serif font

    # --- Text rendering (Montserrat Thin if available) ---
    if FONT_MAIN and FONT_SMALL:
        # Convert to RGB for PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_img)

        # Main prediction (top-left)
        display_pred = (prediction or "").upper()
        pred_text = f"PREDICTION: {display_pred}"
        # shadow
        draw.text((12, 32), pred_text, font=FONT_MAIN, fill=(80, 80, 80))
        # main
        draw.text((10, 30), pred_text, font=FONT_MAIN, fill=(240, 240, 240))

        # Trained model output (below main prediction)
        model_text = last_model_output
        if model_text:
            # shadow
            draw.text((12, 74), model_text, font=FONT_SMALL, fill=(80, 80, 80))
            # main
            draw.text((10, 72), model_text, font=FONT_SMALL, fill=(230, 230, 230))

        # Confidence (top-right)
        conf_percent = int(last_confidence * 100)
        conf_text = f"CONF: {conf_percent}%"
        tw, th = draw.textbbox((0, 0), conf_text, font=FONT_SMALL)[2:]
        # shadow
        draw.text((w - tw - 8, 32), conf_text, font=FONT_SMALL, fill=(80, 80, 80))
        # main
        draw.text((w - tw - 10, 30), conf_text, font=FONT_SMALL, fill=(240, 240, 240))

        # Instructions (bottom-left)
        instr_text = "[S]PEAK  [Q]UIT"
        # shadow
        draw.text((12, h - 28), instr_text, font=FONT_SMALL, fill=(80, 80, 80))
        # main
        draw.text((10, h - 30), instr_text, font=FONT_SMALL, fill=(230, 230, 230))

        # Speaking indicator
        if speaking_mode:
            speak_text = "(SPEAKING)"
            stw, sth = draw.textbbox((0, 0), speak_text, font=FONT_SMALL)[2:]
            # shadow
            draw.text((w - stw - 8, h - 38), speak_text, font=FONT_SMALL, fill=(80, 80, 80))
            # main
            draw.text((w - stw - 10, h - 40), speak_text, font=FONT_SMALL, fill=(240, 240, 240))

        # Convert back to BGR for OpenCV
        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    else:
        # Fallback to OpenCV font if Montserrat is not available
        ui_font = cv2.FONT_HERSHEY_SIMPLEX
        instr_text = "[S]PEAK  [Q]UIT"
        cv2.putText(frame, instr_text, (12, h - 8),
                    ui_font, 0.6, (80, 80, 80), 2, lineType=cv2.LINE_AA)
        cv2.putText(frame, instr_text, (10, h - 10),
                    ui_font, 0.6, (230, 230, 230), 1, lineType=cv2.LINE_AA)

        display_pred = (prediction or "").upper()
        pred_text = f'PREDICTION: {display_pred}'
        cv2.putText(frame, pred_text, (12, 32),
                    ui_font, 1.0, (80, 80, 80), 3, lineType=cv2.LINE_AA)
        cv2.putText(frame, pred_text, (10, 30),
                    ui_font, 1.0, (240, 240, 240), 2, lineType=cv2.LINE_AA)

        model_text = last_model_output
        if model_text:
            cv2.putText(frame, model_text, (12, 62),
                        ui_font, 0.6, (80, 80, 80), 2, lineType=cv2.LINE_AA)
            cv2.putText(frame, model_text, (10, 60),
                        ui_font, 0.6, (230, 230, 230), 1, lineType=cv2.LINE_AA)

        conf_percent = int(last_confidence * 100)
        conf_text = f'CONF: {conf_percent}%'
        (tw, th), _ = cv2.getTextSize(conf_text, ui_font, 0.8, 2)
        cv2.putText(frame, conf_text, (w - tw - 8, 32),
                    ui_font, 0.8, (80, 80, 80), 3, lineType=cv2.LINE_AA)
        cv2.putText(frame, conf_text, (w - tw - 10, 30),
                    ui_font, 0.8, (240, 240, 240), 2, lineType=cv2.LINE_AA)

        if speaking_mode:
            speak_text = "(SPEAKING)"
            (stw, sth), _ = cv2.getTextSize(speak_text, ui_font, 0.7, 2)
            cv2.putText(frame, speak_text, (w - stw - 8, h - 38),
                        ui_font, 0.7, (80, 80, 80), 3, lineType=cv2.LINE_AA)
            cv2.putText(frame, speak_text, (w - stw - 10, h - 40),
                        ui_font, 0.7, (240, 240, 240), 2, lineType=cv2.LINE_AA)

    # Text-to-speech while in speaking mode (enqueue to background thread)
    if speaking_mode:
        now = time.time()
        if prediction and prediction.lower() != "nothing":
            # avoid spamming the same word too frequently
            if prediction != last_spoken_prediction or (now - last_speak_time) > 2.0:
                _speak_queue.put(prediction)
                last_spoken_prediction = prediction
                last_speak_time = now

    cv2.imshow("Sign Language Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        speaking_mode = not speaking_mode
    elif key == ord('q'):
        break

# Clean shutdown for TTS thread
_speak_queue.put(None)

cap.release()
cv2.destroyAllWindows()
