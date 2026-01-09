import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
draw = mp.solutions.drawing_utils

hands = mp_hands.Hands()
face = mp_face.FaceMesh()

LEFT_EYE = [33, 160, 158, 133, 153, 144]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hand_results = hands.process(rgb)
    fingers = 0

    if hand_results.multi_hand_landmarks:
        for hand in hand_results.multi_hand_landmarks:
            draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            lm = hand.landmark
            tips = [8, 12, 16, 20]
            pips = [6, 10, 14, 18]

            for i in range(4):
                if lm[tips[i]].y < lm[pips[i]].y:
                    fingers += 1

    cv2.putText(frame, f"Fingers: {fingers}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    face_results = face.process(rgb)

    if face_results.multi_face_landmarks:
        for f in face_results.multi_face_landmarks:
            eye = []
            for idx in LEFT_EYE:
                p = f.landmark[idx]
                eye.append(
                    (int(p.x * frame.shape[1]), int(p.y * frame.shape[0])))

            eye_open = eye[1][1] < eye[5][1]

            status = "Eyes Open" if eye_open else "Eyes Closed"
            color = (0, 255, 0) if eye_open else (0, 0, 255)

            cv2.putText(frame, status,
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                        1, color, 2)

            for p in eye:
                cv2.circle(frame, p, 2, (255, 0, 0), -1)

    cv2.imshow("Simple Hand + Eye Detector", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
