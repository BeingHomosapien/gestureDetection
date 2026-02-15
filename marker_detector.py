import cv2
import numpy as np
from collections import deque
import time


class MarkerDetector:
    """Detects colored markers on fingertips"""

    def __init__(self):
        # Define color ranges in HSV for different markers
        # You can adjust these based on your actual marker colors
        self.color_ranges = {
            'blue': {
                'lower': np.array([100, 150, 70]),
                'upper': np.array([130, 255, 255])
            },
            'green': {
                'lower': np.array([40, 70, 70]),
                'upper': np.array([80, 255, 255])
            },
            'yellow': {
                'lower': np.array([20, 100, 100]),
                'upper': np.array([30, 255, 255])
            },
            'purple': {
                'lower': np.array([130, 100, 100]),
                'upper': np.array([160, 255, 255])
            }
        }

        # Store marker positions history for tracking
        self.marker_positions = {color: deque(maxlen=30) for color in self.color_ranges.keys()}

        # Minimum contour area to filter noise
        self.min_area = 100

    def detect_markers(self, frame):
        """Detect all colored markers in the frame"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detected_markers = {}

        for color_name, ranges in self.color_ranges.items():
            # Create mask for the color
            mask = cv2.inRange(hsv, ranges['lower'], ranges['upper'])

            # Apply morphological operations to reduce noise
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.erode(mask, kernel, iterations=1)
            mask = cv2.dilate(mask, kernel, iterations=2)

            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                # Find the largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)

                if area > self.min_area:
                    # Get the center of the marker
                    M = cv2.moments(largest_contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])

                        detected_markers[color_name] = {
                            'position': (cx, cy),
                            'area': area,
                            'contour': largest_contour
                        }

                        # Store position in history
                        self.marker_positions[color_name].append((cx, cy))

        return detected_markers

    def draw_markers(self, frame, detected_markers):
        """Draw detected markers on the frame"""
        for color_name, marker_data in detected_markers.items():
            x, y = marker_data['position']

            # Draw circle at marker position
            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

            # Draw label
            cv2.putText(frame, color_name, (x + 15, y - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # Draw contour
            cv2.drawContours(frame, [marker_data['contour']], -1, (0, 255, 0), 2)

        return frame

    def get_marker_trail(self, color_name):
        """Get the trail of a specific marker"""
        return list(self.marker_positions.get(color_name, []))


def main():
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = MarkerDetector()

    print("Marker Detection System")
    print("=" * 50)
    print("Press 'q' to quit")
    print("Press 'c' to calibrate colors (adjust lighting)")
    print("=" * 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip frame for mirror effect
        frame = cv2.flip(frame, 1)

        # Detect markers
        detected_markers = detector.detect_markers(frame)

        # Draw markers
        frame = detector.draw_markers(frame, detected_markers)

        # Display count of detected markers
        cv2.putText(frame, f"Markers detected: {len(detected_markers)}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show marker names
        y_offset = 60
        for color_name in detected_markers.keys():
            cv2.putText(frame, f"- {color_name}",
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 25

        # Display frame
        cv2.imshow('Marker Detection', frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
