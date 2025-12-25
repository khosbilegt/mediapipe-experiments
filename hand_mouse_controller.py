import pyautogui
import math

class HandMouseController:
    """
    Controls the OS mouse using hand landmarks.
    Supports:
        - Moving cursor with index finger
        - Pinch to left click
    """

    INDEX_TIP = 8
    THUMB_TIP = 4

    def __init__(self, pinch_threshold_px=30, smoothing=0.2):
        self.pinch_threshold_px = pinch_threshold_px
        self.smoothing = smoothing
        self.prev_x = None
        self.prev_y = None
        pyautogui.PAUSE = 0  # remove internal pauses

        self.screen_w, self.screen_h = pyautogui.size()
        self.mouse_down = False

    def update(self, hand_landmarks, frame):
        """
        Update mouse state based on landmarks.
        :param hand_landmarks: list of 21 normalized landmarks
        :param frame: current camera frame (for size)
        """
        h, w, _ = frame.shape

        # Map index finger tip to screen coordinates
        index_tip = hand_landmarks[self.INDEX_TIP]
        target_x = int(index_tip.x * self.screen_w)
        target_y = int(index_tip.y * self.screen_h)

        # Smooth movement
        if self.prev_x is None:
            screen_x, screen_y = target_x, target_y
        else:
            screen_x = self.prev_x + (target_x - self.prev_x) * self.smoothing
            screen_y = self.prev_y + (target_y - self.prev_y) * self.smoothing

        self.prev_x, self.prev_y = screen_x, screen_y

        # Move mouse
        pyautogui.moveTo(screen_x, screen_y, duration=0, _pause=False)

        # Handle pinch
        if self._is_pinching(hand_landmarks, frame):
            if not self.mouse_down:
                pyautogui.mouseDown(button='left', _pause=False)
                self.mouse_down = True
        else:
            if self.mouse_down:
                pyautogui.mouseUp(button='left', _pause=False)
                self.mouse_down = False

    def _is_pinching(self, hand_landmarks, frame):
        """Returns True if thumb tip and index tip are close enough."""
        h, w, _ = frame.shape
        thumb = hand_landmarks[self.THUMB_TIP]
        index = hand_landmarks[self.INDEX_TIP]

        tx, ty = int(thumb.x * w), int(thumb.y * h)
        ix, iy = int(index.x * w), int(index.y * h)
        distance = math.hypot(tx - ix, ty - iy)
        return distance < self.pinch_threshold_px
