import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

# Load the gesture classifier model
model = tf.keras.models.load_model("hand_gesture_model.h5")
gesture_labels = ["Open", "Fist"]  # Update based on your trained classes

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the image for a selfie view
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Flatten landmarks
            landmark_list = []
            for lm in hand_landmarks.landmark:
                landmark_list.extend([lm.x, lm.y, lm.z])  # 21 * 3 = 63

            # Normalize input shape
            input_data = np.array(landmark_list).reshape(1, -1)

            # Predict gesture
            prediction = model.predict(input_data)
            gesture_id = np.argmax(prediction)
            confidence = np.max(prediction)

            # Display prediction
            label = f"{gesture_labels[gesture_id]} ({confidence:.2f})"
            cv2.putText(frame, label, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Hand Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
