import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from hand_mouse_controller import HandMouseController

# ---------------- Drawing helper ----------------
def draw_landmarks(image, detection_result):
    annotated = image.copy()
    h, w, _ = annotated.shape

    for hand_landmarks in detection_result.hand_landmarks:
        for i, lm in enumerate(hand_landmarks):
            cx, cy = int(lm.x * w), int(lm.y * h)

            if i == 8:  # index finger tip = red
                cv2.circle(annotated, (cx, cy), 8, (0, 0, 255), -1)
            else:
                cv2.circle(annotated, (cx, cy), 5, (0, 255, 0), -1)

    return annotated

# ---------------- Setup MediaPipe ----------------
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    running_mode=vision.RunningMode.VIDEO
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # reduce resolution for speed
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

timestamp_ms = 0
hand_mouse = HandMouseController(pinch_threshold_px=30, smoothing=0.2)

# ---------------- Main loop ----------------
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp_ms += 33  # simulate ~30 FPS
    result = detector.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks and result.handedness:
        # Only use right hand
        for hand_lms, handedness in zip(result.hand_landmarks, result.handedness):
            if handedness[0].category_name != "Right":
                continue
            hand_mouse.update(hand_lms, frame)

        frame = draw_landmarks(frame, result)

    cv2.imshow("MediaPipe Hands (Tasks API)", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
detector.close()