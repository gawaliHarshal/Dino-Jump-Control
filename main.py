import cv2
import mediapipe as mp
import pyautogui
import time

# Initialize MediaPipe pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0)

# Previous position and time
prev_y = None
prev_time = time.time()
cooldown = 0.3  # shorter cooldown
last_jump = 0

# Thresholds
jump_speed_threshold = 1.2  # more sensitive for dino game
stable_delay = 0.02  # movement must be fast

print("🦖 Dino Jump Assistant Active — Jump Up to Hit SPACE")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    curr_time = time.time()

    if result.pose_landmarks:
        landmarks = result.pose_landmarks.landmark
        # Shoulder center y
        left = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        curr_y = (left.y + right.y) / 2

        # Draw pose
        mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        if prev_y is not None:
            dy = prev_y - curr_y
            dt = curr_time - prev_time
            speed = dy / dt if dt > 0 else 0

            # Trigger jump
            if speed > jump_speed_threshold and (curr_time - last_jump) > cooldown:
                print("⬆️ JUMP triggered!")
                pyautogui.press('space')
                last_jump = curr_time

        prev_y = curr_y
        prev_time = curr_time

    cv2.putText(frame, "Jump to press SPACE (Press Q to quit)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Dino Jump Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
