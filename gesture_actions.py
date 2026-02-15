import cv2
import numpy as np
from gesture_recognizer import GestureRecognizer
import time


class GestureActionMapper:
    """Maps recognized gestures to specific actions"""

    def __init__(self):
        self.recognizer = GestureRecognizer()
        self.last_gesture = None
        self.last_action_time = 0
        self.action_cooldown = 1.0  # Seconds between actions

        # Map gestures to actions
        self.gesture_actions = {
            'Point': self.action_cursor_mode,
            'Peace': self.action_take_screenshot,
            'Open Palm': self.action_pause,
            'Swipe Right': self.action_next,
            'Swipe Left': self.action_previous,
            'Swipe Up': self.action_volume_up,
            'Swipe Down': self.action_volume_down,
            'Pinch': self.action_zoom_in,
            'Spread': self.action_zoom_out,
        }

        # Action history for display
        self.action_history = []
        self.max_history = 10

    def can_trigger_action(self, gesture):
        """Check if enough time has passed to trigger an action"""
        current_time = time.time()
        if gesture != self.last_gesture or (current_time - self.last_action_time) > self.action_cooldown:
            return True
        return False

    def trigger_action(self, gesture):
        """Trigger action for a gesture"""
        if gesture in self.gesture_actions and self.can_trigger_action(gesture):
            action_func = self.gesture_actions[gesture]
            action_func()

            self.last_gesture = gesture
            self.last_action_time = time.time()

            # Add to history
            timestamp = time.strftime("%H:%M:%S")
            self.action_history.append(f"[{timestamp}] {gesture}")
            if len(self.action_history) > self.max_history:
                self.action_history.pop(0)

    # Action methods (customize these for your use case)

    def action_cursor_mode(self):
        """Point gesture - could control cursor"""
        print("ACTION: Cursor Mode Activated")

    def action_take_screenshot(self):
        """Peace gesture - take screenshot"""
        print("ACTION: Taking Screenshot")
        # Add actual screenshot logic here
        # import pyautogui
        # pyautogui.screenshot('screenshot.png')

    def action_pause(self):
        """Open palm - pause/play"""
        print("ACTION: Pause/Play Toggle")
        # Could integrate with media players

    def action_next(self):
        """Swipe right - next item"""
        print("ACTION: Next →")

    def action_previous(self):
        """Swipe left - previous item"""
        print("ACTION: ← Previous")

    def action_volume_up(self):
        """Swipe up - increase volume"""
        print("ACTION: Volume Up ↑")

    def action_volume_down(self):
        """Swipe down - decrease volume"""
        print("ACTION: Volume Down ↓")

    def action_zoom_in(self):
        """Pinch - zoom in"""
        print("ACTION: Zoom In +")

    def action_zoom_out(self):
        """Spread - zoom out"""
        print("ACTION: Zoom Out -")

    def draw_action_history(self, frame):
        """Draw action history on frame"""
        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (frame.shape[1] - 350, 10),
                     (frame.shape[1] - 10, 300), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Draw title
        cv2.putText(frame, "Action History", (frame.shape[1] - 340, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Draw history
        y_offset = 65
        for action in reversed(self.action_history):
            cv2.putText(frame, action, (frame.shape[1] - 340, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            y_offset += 25

        return frame

    def draw_gesture_mappings(self, frame):
        """Draw gesture-action mappings"""
        mappings = [
            "Gesture Mappings:",
            "Point → Cursor Mode",
            "Peace → Screenshot",
            "Palm → Pause/Play",
            "Swipe R/L → Next/Prev",
            "Swipe U/D → Vol+/-",
            "Pinch/Spread → Zoom"
        ]

        y_offset = 60
        for mapping in mappings:
            cv2.putText(frame, mapping, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            y_offset += 25

        return frame


def main():
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mapper = GestureActionMapper()

    print("Gesture Action Mapper")
    print("=" * 60)
    print("Perform gestures to trigger actions!")
    print("=" * 60)
    print("Available gestures:")
    for gesture, action_func in mapper.gesture_actions.items():
        print(f"  {gesture:15} → {action_func.__doc__}")
    print("=" * 60)
    print("Press 'q' to quit")
    print("=" * 60)

    show_mappings = True

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip frame for mirror effect
        frame = cv2.flip(frame, 1)

        # Detect markers
        detected_markers = mapper.recognizer.detector.detect_markers(frame)

        # Recognize gesture
        gesture, confidence = mapper.recognizer.recognize_gesture(detected_markers)

        # Recognize motion gesture
        motion_gesture = mapper.recognizer.recognize_motion_gesture(detected_markers)

        # Trigger actions based on gestures
        if gesture != "None" and gesture != "Unknown" and confidence > 0.7:
            mapper.trigger_action(gesture)

        if motion_gesture:
            mapper.trigger_action(motion_gesture)

        # Draw markers
        frame = mapper.recognizer.detector.draw_markers(frame, detected_markers)

        # Draw connections
        frame = mapper.recognizer.draw_connections(frame, detected_markers)

        # Draw gesture info
        frame = mapper.recognizer.draw_gesture_info(frame, gesture, confidence, motion_gesture)

        # Draw action history
        frame = mapper.draw_action_history(frame)

        # Draw gesture mappings
        if show_mappings:
            frame = mapper.draw_gesture_mappings(frame)

        # Display marker count
        cv2.putText(frame, f"Markers: {len(detected_markers)}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Display frame
        cv2.imshow('Gesture Actions', frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            show_mappings = not show_mappings

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
