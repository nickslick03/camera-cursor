import cv2
import mediapipe as mp
import mouse
from screeninfo import get_monitors


def main():
    def are_fingers_touching(landmark1, landmark2, close_max):
        return abs(landmark1.x - landmark2.x) < close_max and abs(landmark1.y - landmark2.y) < close_max

    def click_finger_tracker(start_max = .04, stop_max = .05):
        is_touching = False
        def check(landmark1, landmark2):
            nonlocal is_touching
            now_touching = are_fingers_touching(landmark1, landmark2, stop_max if is_touching else start_max)
            if is_touching != now_touching:
                is_touching = now_touching
                return now_touching
            else:
                return None
        return check

    monitor = [m for m in get_monitors() if m.is_primary][0]
    width = monitor.width
    height = monitor.height

    right_thumb_middle = click_finger_tracker()
    right_thumb_ring = click_finger_tracker()
    right_thumb_pinky = click_finger_tracker()

    left_thumb_index = click_finger_tracker()
    curr_y = None


    def condense(coordinate, scale = .1):
        return (coordinate - scale) * (1 / (1 - scale * 2))

    # Initialize MediaPipe Hands and drawing utilities
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    # Set up hand tracking with default parameters
    hands = mp_hands.Hands(
        max_num_hands=2,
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
                    thumb = hand_landmarks.landmark[4]
                    index = hand_landmarks.landmark[8]
                    scroll = left_thumb_index(thumb, index)
                    if scroll is True and curr_y is None:
                        curr_y = index.y
                    elif scroll is not False and curr_y:
                        diff = curr_y - index.y
                        curr_y = index.y
                        print(diff)
                        mouse.wheel(diff * 50)
                    elif scroll is False:
                        curr_y = None

                elif handedness == 'Right':
                    thumb = hand_landmarks.landmark[4]
                    index = hand_landmarks.landmark[8]
                    middle = hand_landmarks.landmark[12]
                    ring = hand_landmarks.landmark[16]
                    pinky = hand_landmarks.landmark[20]
                    mouse.move(
                        x=condense(index.x) * width,
                        y=condense(index.y) * height,
                        absolute=True,
                        duration=0.01)
                    if right_thumb_middle(thumb, middle):
                        mouse.click(mouse.LEFT)
                    if right_thumb_ring(thumb, ring):
                        mouse.click(mouse.RIGHT)
                    pinky_status = right_thumb_pinky(thumb, pinky)
                    if pinky_status is not None:
                        if pinky_status:
                            mouse.press(mouse.LEFT)
                        else:
                            mouse.release(mouse.LEFT)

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

if __name__ == "__main__":
    main()