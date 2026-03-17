import cv2
import mediapipe as mp
import random

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

def detect_gesture(lm_list, hand_type):

    fingers = []

    # Thumb detection (depends on left/right hand)
    if hand_type == "Right":
        if lm_list[4][1] < lm_list[3][1]:
            fingers.append(1)
        else:
            fingers.append(0)
    else:
        if lm_list[4][1] > lm_list[3][1]:
            fingers.append(1)
        else:
            fingers.append(0)

    # Other fingers
    tip_ids = [8, 12, 16, 20]

    for tip in tip_ids:
        if lm_list[tip][2] < lm_list[tip-2][2]:
            fingers.append(1)
        else:
            fingers.append(0)

    total = sum(fingers)

    if total == 0:
        return "Rock"

    elif total == 5:
        return "Paper"

    elif fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
        return "Scissors"

    else:
        return "Unknown"


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:

    success, img = cap.read()

    if not success:
        break

    img = cv2.flip(img, 1)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(img_rgb)

    player_move = "None"

    if results.multi_hand_landmarks:

        for handLms, handedness in zip(results.multi_hand_landmarks,
                                       results.multi_handedness):

            hand_type = handedness.classification[0].label

            lm_list = []

            h, w, c = img.shape

            for id, lm in enumerate(handLms.landmark):

                cx, cy = int(lm.x * w), int(lm.y * h)

                lm_list.append((id, cx, cy))

            if lm_list:

                player_move = detect_gesture(lm_list, hand_type)

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    computer_move = random.choice(["Rock", "Paper", "Scissors"])

    # Dark orange text
    cv2.putText(img, f'Player: {player_move}', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 140, 255), 2)



    cv2.imshow("Rock Paper Scissors", img)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()