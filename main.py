import cv2
import mediapipe as mp
import mouse
from screeninfo import get_monitors

monitor = [m for m in get_monitors() if m.is_primary][0]
width = monitor.width
height = monitor.height

# Initialize MediaPipe Hands and drawing utilities
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Set up hand tracking with default parameters
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.4,
    min_tracking_confidence=0.4
)

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

frame_counter = 1
nth_frame = 10

while cap.isOpened():

    if frame_counter == nth_frame:
        frame_counter = 1
    else:
        frame_counter += 1
        continue

    success, frame = cap.read()
    if not success:
        print("Ignoring empty frame.")
        continue

    # Flip and convert the color space
    frame = cv2.flip(frame, 1)  # Mirror the image
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the image and find hands
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            # Get the handedness label ('Left' or 'Right')
            handedness = results.multi_handedness[hand_idx].classification[0].label

            if handedness == 'Left':
                pass
            elif handedness == 'Right':
                landmark = hand_landmarks.landmark[4]
                print(f"right thumb tip: x={landmark.x}, y={landmark.y}")
                mouse.move(landmark.x * width, landmark.y * height, absolute=True, duration=0.01)

    #Draw hand landmarks
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Show the frame
    cv2.imshow('MediaPipe Hands', frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
hands.close()
