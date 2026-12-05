import cv2
from ultralytics import YOLO
import mediapipe as mp


model = YOLO("yolo11n.pt")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6 , min_tracking_confidence=0.6)
def count_fingers(hand_landmarks, handedness):
    lm = hand_landmarks.landmark
    fingers = 0

    # Thumb: compare x position (depends on left/right hand)
    if handedness == "Right":
        fingers += lm[4].x < lm[3].x
    else:
        fingers += lm[4].x > lm[3].x

    # Other four fingers: tip above the lower joint means finger is up
    for tip, joint in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        fingers += lm[tip].y < lm[joint].y

    return fingers

def name_gesture(n):
    return {0: "Fist", 1: "One", 2: "Peace / Two", 5: "Open palm"}.get(n, f"{n} fingers")

cap = cv2.VideoCapture(0)          # 0 = default webcam
while True:
    ret, frame = cap.read()
    if not ret:
        break
    results  = model(frame,verbose=False)[0]
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        label = model.names[int(box.cls[0])]
        if conf < 0.5:
            continue
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    # ---------------- MEDIAPIPE HAND DETECTION ----------------

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hand_results = hands.process(rgb)

    if hand_results.multi_hand_landmarks:

        for hand_landmarks, hand_info in zip(
            hand_results.multi_hand_landmarks,
            hand_results.multi_handedness
        ):

            # Identify left or right hand
            side = hand_info.classification[0].label

            # Count fingers
            n = count_fingers(hand_landmarks, side)

            # Recognize gesture
            gesture = name_gesture(n)

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Display finger count and gesture
            cv2.putText(
                frame,
                f"{side}: {gesture} ({n})",
                (10, 40 if side == "Left" else 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )
    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()