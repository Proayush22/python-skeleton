import cv2
import mediapipe as mp
import numpy as np

cap = cv2.VideoCapture(0)

mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)

while True:
    ret, img = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    pose_results = pose.process(img_rgb)
    hands_results = hands.process(img_rgb)

    img_annotated = img.copy()

    hand_raised = False

    if pose_results.pose_landmarks:
        if pose_results.pose_landmarks:
            red_dot = mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=-1, circle_radius=3)
            green_lines = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)

            mp_drawing.draw_landmarks(img, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS, red_dot, green_lines)

        right_wrist = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST]
        left_wrist = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_WRIST]
        nose = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]

        wrist_y = min(right_wrist.y, left_wrist.y) * img.shape[0]  # Choose the higher wrist
        nose_y = nose.y * img.shape[0]

        if wrist_y < nose_y:
            hand_raised = True
            cv2.putText(img, "Hand Raised", (10, 20),cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    if hands_results.multi_hand_landmarks:
        for hand_landmarks in hands_results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(img_annotated, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
            pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            middle = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
            middle_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]

            # finger coordinates
            index_x, index_y = int(index_tip.x * img.shape[1]), int(index_tip.y * img.shape[0])
            middle_x, middle_y = int(middle_tip.x * img.shape[1]), int(middle_tip.y * img.shape[0])
            ring_x, ring_y = int(ring_tip.x * img.shape[1]), int(ring_tip.y * img.shape[0])
            pinky_x, pinky_y = int(pinky_tip.x * img.shape[1]), int(pinky_tip.y * img.shape[0])
            thumb_x, thumb_y = int(thumb_tip.x * img.shape[1]), int(thumb_tip.y * img.shape[0])
            middle_y = int(middle.y * img.shape[0])
            middle_mcp_y = int(middle_mcp.y * img.shape[0])


            if (index_y < thumb_y and index_y < pinky_y) and (ring_y < thumb_y and ring_y < pinky_y) and (middle_y < thumb_y and middle_y < pinky_y) and (pinky_y > middle_y and thumb_y > middle_y) and (wrist_y < nose_y):
                cv2.putText(img_annotated, "We have a tribute as a volunteer!", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # for side by side
    combined_frame = np.hstack((img, img_annotated))
    cv2.imshow('Project', combined_frame)

    if cv2.waitKey(1) & 0xFF == ord('q '):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
