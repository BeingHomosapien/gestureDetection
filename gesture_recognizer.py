import cv2
import numpy as np
import math
from marker_detector import MarkerDetector


class GestureRecognizer:
    """Recognizes gestures based on marker positions"""

    def __init__(self):
        self.detector = MarkerDetector()
        self.current_gesture = "None"
        self.gesture_history = []
        self.confidence = 0.0

    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

    def calculate_angle(self, point1, point2, point3):
        """Calculate angle formed by three points (point2 is the vertex)"""
        a = np.array(point1)
        b = np.array(point2)
        c = np.array(point3)

        ba = a - b
        bc = c - b

        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))

        return np.degrees(angle)

    def get_centroid(self, markers):
        """Calculate centroid of all markers"""
        if not markers:
            return None

        x_coords = [marker['position'][0] for marker in markers.values()]
        y_coords = [marker['position'][1] for marker in markers.values()]

        return (int(np.mean(x_coords)), int(np.mean(y_coords)))

    def recognize_gesture(self, detected_markers):
        """Recognize gesture based on detected markers"""
        num_markers = len(detected_markers)

        if num_markers == 0:
            return "None", 0.0

        # Get marker positions
        positions = {color: data['position'] for color, data in detected_markers.items()}

        # Define gestures based on marker count and configuration
        gesture = "Unknown"
        confidence = 0.0

        # Single marker gestures
        if num_markers == 1:
            gesture = "Point"
            confidence = 1.0

        # Two marker gestures
        elif num_markers == 2:
            marker_list = list(positions.values())
            distance = self.calculate_distance(marker_list[0], marker_list[1])

            if distance < 50:
                gesture = "Pinch"
                confidence = 0.9
            elif distance > 150:
                gesture = "Spread"
                confidence = 0.85
            else:
                gesture = "Peace"
                confidence = 0.8

        # Three marker gestures
        elif num_markers == 3:
            marker_list = list(positions.values())

            # Check if markers form a line (hand extended)
            if len(marker_list) == 3:
                angle = self.calculate_angle(marker_list[0], marker_list[1], marker_list[2])

                if 150 < angle < 180:
                    gesture = "Three Extended"
                    confidence = 0.85
                else:
                    gesture = "Triangle"
                    confidence = 0.75

        # Four marker gestures (all available colors)
        elif num_markers == 4:
            marker_list = list(positions.values())

            # Calculate spread of markers
            centroid = self.get_centroid(detected_markers)
            if centroid:
                distances = [self.calculate_distance(pos, centroid) for pos in marker_list]
                avg_distance = np.mean(distances)

                if avg_distance > 100:
                    gesture = "Open Palm"
                    confidence = 0.9
                else:
                    gesture = "Closed Hand"
                    confidence = 0.85

        return gesture, confidence

    def recognize_motion_gesture(self, detected_markers):
        """Recognize gestures based on motion (requires marker history)"""
        # Check for swipe gestures based on marker trails
        motion_gesture = None

        for color, positions in self.detector.marker_positions.items():
            if len(positions) >= 10:
                # Get the last 10 positions
                recent_positions = list(positions)[-10:]

                # Calculate horizontal and vertical movement
                x_movement = recent_positions[-1][0] - recent_positions[0][0]
                y_movement = recent_positions[-1][1] - recent_positions[0][1]

                # Detect swipes
                if abs(x_movement) > 100 and abs(y_movement) < 50:
                    if x_movement > 0:
                        motion_gesture = "Swipe Right"
                    else:
                        motion_gesture = "Swipe Left"
                elif abs(y_movement) > 100 and abs(x_movement) < 50:
                    if y_movement > 0:
                        motion_gesture = "Swipe Down"
                    else:
                        motion_gesture = "Swipe Up"
                elif abs(x_movement) > 50 and abs(y_movement) > 50:
                    motion_gesture = "Diagonal Swipe"

        return motion_gesture

    def draw_gesture_info(self, frame, gesture, confidence, motion_gesture=None):
        """Draw gesture information on frame"""
        # Draw gesture name
        gesture_text = f"Gesture: {gesture}"
        cv2.putText(frame, gesture_text, (10, frame.shape[0] - 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Draw confidence
        conf_text = f"Confidence: {confidence:.2f}"
        cv2.putText(frame, conf_text, (10, frame.shape[0] - 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Draw motion gesture if detected
        if motion_gesture:
            cv2.putText(frame, f"Motion: {motion_gesture}", (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        return frame

    def draw_connections(self, frame, detected_markers):
        """Draw lines connecting markers to visualize hand structure"""
        if len(detected_markers) >= 2:
            positions = [data['position'] for data in detected_markers.values()]

            # Draw lines between markers
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    cv2.line(frame, positions[i], positions[j], (255, 0, 0), 1)

        # Draw centroid
        centroid = self.get_centroid(detected_markers)
        if centroid:
            cv2.circle(frame, centroid, 8, (0, 0, 255), -1)
            cv2.putText(frame, "Center", (centroid[0] + 10, centroid[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        return frame


def main():
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    recognizer = GestureRecognizer()

    print("Gesture Recognition System")
    print("=" * 50)
    print("Available colors: Blue, Green, Yellow, Purple")
    print("=" * 50)
    print("Gestures that can be recognized:")
    print("- Point (1 marker)")
    print("- Peace/Pinch/Spread (2 markers)")
    print("- Three Extended/Triangle (3 markers)")
    print("- Open Palm/Closed Hand (4 markers - all colors)")
    print("- Swipe gestures (motion-based)")
    print("=" * 50)
    print("Press 'q' to quit")
    print("Press 's' to toggle connections")
    print("=" * 50)

    show_connections = True

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip frame for mirror effect
        frame = cv2.flip(frame, 1)

        # Detect markers
        detected_markers = recognizer.detector.detect_markers(frame)

        # Recognize static gesture
        gesture, confidence = recognizer.recognize_gesture(detected_markers)

        # Recognize motion gesture
        motion_gesture = recognizer.recognize_motion_gesture(detected_markers)

        # Draw markers
        frame = recognizer.detector.draw_markers(frame, detected_markers)

        # Draw connections between markers
        if show_connections:
            frame = recognizer.draw_connections(frame, detected_markers)

        # Draw gesture info
        frame = recognizer.draw_gesture_info(frame, gesture, confidence, motion_gesture)

        # Display marker count
        cv2.putText(frame, f"Markers: {len(detected_markers)}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Display frame
        cv2.imshow('Gesture Recognition', frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            show_connections = not show_connections

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
