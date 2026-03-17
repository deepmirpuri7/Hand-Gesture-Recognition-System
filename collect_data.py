import cv2
import mediapipe as mp
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

label = input("Enter the label (e.g., A): ")
save_dir = f'dataset/{label}'
os.makedirs(save_dir, exist_ok=True)

# Start numbering after the last existing image so we always append
existing_files = [f for f in os.listdir(save_dir) if f.lower().endswith(".jpg")]
if existing_files:
    try:
        existing_indices = [int(os.path.splitext(f)[0]) for f in existing_files]
        i = max(existing_indices) + 1
    except ValueError:
        # If filenames are not purely numeric, just append after the count
        i = len(existing_files)
else:
    i = 0

# Start in preview mode; only record when user presses 's'
recording = False
paused = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    h, w, _ = frame.shape

    # Draw a fixed guidance box in the top-left so the user knows where to place their hand
    box_width, box_height = int(w * 0.5), int(h * 0.5)
    box_x1, box_y1 = 10, 10  # top-left corner with small margin
    box_x2 = min(w, box_x1 + box_width)
    box_y2 = min(h, box_y1 + box_height)

    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), (255, 0, 0), 2)

    # Draw MediaPipe hand landmarks (always visible)
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            # Save only when recording and not paused
            if recording and not paused:
                roi = frame[box_y1:box_y2, box_x1:box_x2]
                if roi.size == 0:
                    continue
                cv2.imwrite(f"{save_dir}/{i}.jpg", roi)
                i += 1

    # Show current status at the bottom
    if not recording:
        status_text = "Preview (press 's' to start recording, 'q' to quit)"
    elif paused:
        status_text = "Paused (press 'p' to continue, 'q' to quit)"
    else:
        status_text = "Recording (press 'p' to pause, 'q' to quit)"

    cv2.putText(frame, status_text, (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Collecting", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        recording = True
        paused = False
    elif key == ord('p'):   # pause
        if recording:
            paused = True
    elif key == ord('p'):   # continue
        if recording:
            paused = False
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
