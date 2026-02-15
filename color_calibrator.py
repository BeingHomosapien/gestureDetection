import cv2
import numpy as np


class ColorCalibrator:
    """Tool to calibrate HSV color ranges for markers"""

    def __init__(self):
        self.selected_color = 'blue'
        self.window_name = 'Color Calibrator'

        # Initial HSV values
        self.h_min = 0
        self.h_max = 180
        self.s_min = 0
        self.s_max = 255
        self.v_min = 0
        self.v_max = 255

    def nothing(self, x):
        """Dummy callback for trackbars"""
        pass

    def create_trackbars(self):
        """Create trackbars for HSV adjustment"""
        cv2.namedWindow(self.window_name)

        # Create trackbars for HSV ranges
        cv2.createTrackbar('H Min', self.window_name, 0, 179, self.nothing)
        cv2.createTrackbar('H Max', self.window_name, 179, 179, self.nothing)
        cv2.createTrackbar('S Min', self.window_name, 0, 255, self.nothing)
        cv2.createTrackbar('S Max', self.window_name, 255, 255, self.nothing)
        cv2.createTrackbar('V Min', self.window_name, 0, 255, self.nothing)
        cv2.createTrackbar('V Max', self.window_name, 255, 255, self.nothing)

        # Set default values for blue
        cv2.setTrackbarPos('H Min', self.window_name, 100)
        cv2.setTrackbarPos('H Max', self.window_name, 130)
        cv2.setTrackbarPos('S Min', self.window_name, 150)
        cv2.setTrackbarPos('S Max', self.window_name, 255)
        cv2.setTrackbarPos('V Min', self.window_name, 70)
        cv2.setTrackbarPos('V Max', self.window_name, 255)

    def get_trackbar_values(self):
        """Get current trackbar values"""
        self.h_min = cv2.getTrackbarPos('H Min', self.window_name)
        self.h_max = cv2.getTrackbarPos('H Max', self.window_name)
        self.s_min = cv2.getTrackbarPos('S Min', self.window_name)
        self.s_max = cv2.getTrackbarPos('S Max', self.window_name)
        self.v_min = cv2.getTrackbarPos('V Min', self.window_name)
        self.v_max = cv2.getTrackbarPos('V Max', self.window_name)

    def print_values(self):
        """Print current HSV values in code format"""
        print("\n" + "="*60)
        print(f"Color: {self.selected_color}")
        print("Add this to your marker_detector.py:")
        print("-"*60)
        print(f"'{self.selected_color}': {{")
        print(f"    'lower': np.array([{self.h_min}, {self.s_min}, {self.v_min}]),")
        print(f"    'upper': np.array([{self.h_max}, {self.s_max}, {self.v_max}])")
        print("}")
        print("="*60)

    def run(self):
        """Run the calibration tool"""
        # Initialize camera
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.create_trackbars()

        print("\n" + "="*60)
        print("Color Calibration Tool")
        print("="*60)
        print("Instructions:")
        print("1. Place your colored marker in front of the camera")
        print("2. Adjust the trackbars until only the marker is white in the mask")
        print("3. Press 'p' to print the HSV values")
        print("4. Press 's' to save values to a file")
        print("5. Press 'q' to quit")
        print("="*60)
        print("\nPreset colors:")
        print("1 - Blue | 2 - Green | 3 - Yellow | 4 - Purple")
        print("="*60)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)

            # Convert to HSV
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            # Get current trackbar values
            self.get_trackbar_values()

            # Create mask
            lower = np.array([self.h_min, self.s_min, self.v_min])
            upper = np.array([self.h_max, self.s_max, self.v_max])
            mask = cv2.inRange(hsv, lower, upper)

            # Apply morphological operations
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.erode(mask, kernel, iterations=1)
            mask = cv2.dilate(mask, kernel, iterations=2)

            # Apply mask to frame
            result = cv2.bitwise_and(frame, frame, mask=mask)

            # Find contours to show detected area
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                if area > 100:
                    cv2.drawContours(frame, [largest_contour], -1, (0, 255, 0), 2)
                    M = cv2.moments(largest_contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            # Add text overlay with current values
            info_text = f"Color: {self.selected_color} | H:{self.h_min}-{self.h_max} S:{self.s_min}-{self.s_max} V:{self.v_min}-{self.v_max}"
            cv2.putText(frame, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Stack images for display
            mask_3channel = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            top_row = np.hstack([frame, result])
            bottom_row = np.hstack([mask_3channel, hsv])

            # Resize for better viewing
            top_row = cv2.resize(top_row, (1280, 240))
            bottom_row = cv2.resize(bottom_row, (1280, 240))

            combined = np.vstack([top_row, bottom_row])

            cv2.imshow(self.window_name, combined)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('p'):
                self.print_values()
            elif key == ord('s'):
                self.save_values()
            elif key == ord('1'):
                self.load_preset('blue')
            elif key == ord('2'):
                self.load_preset('green')
            elif key == ord('3'):
                self.load_preset('yellow')
            elif key == ord('4'):
                self.load_preset('purple')

        cap.release()
        cv2.destroyAllWindows()

    def load_preset(self, color):
        """Load preset values for a color"""
        presets = {
            'blue': {'h_min': 100, 'h_max': 130, 's_min': 150, 's_max': 255, 'v_min': 70, 'v_max': 255},
            'green': {'h_min': 40, 'h_max': 80, 's_min': 70, 's_max': 255, 'v_min': 70, 'v_max': 255},
            'yellow': {'h_min': 20, 'h_max': 30, 's_min': 100, 's_max': 255, 'v_min': 100, 'v_max': 255},
            'purple': {'h_min': 130, 'h_max': 160, 's_min': 100, 's_max': 255, 'v_min': 100, 'v_max': 255}
        }

        if color in presets:
            self.selected_color = color
            preset = presets[color]
            cv2.setTrackbarPos('H Min', self.window_name, preset['h_min'])
            cv2.setTrackbarPos('H Max', self.window_name, preset['h_max'])
            cv2.setTrackbarPos('S Min', self.window_name, preset['s_min'])
            cv2.setTrackbarPos('S Max', self.window_name, preset['s_max'])
            cv2.setTrackbarPos('V Min', self.window_name, preset['v_min'])
            cv2.setTrackbarPos('V Max', self.window_name, preset['v_max'])
            print(f"\nLoaded preset for {color}")

    def save_values(self):
        """Save calibrated values to a file"""
        import os
        os.makedirs("calibrated_values", exist_ok=True)
        filename = f"calibrated_values/calibrated_{self.selected_color}.txt"
        with open(filename, 'w') as f:
            f.write(f"Color: {self.selected_color}\n")
            f.write(f"Lower: np.array([{self.h_min}, {self.s_min}, {self.v_min}])\n")
            f.write(f"Upper: np.array([{self.h_max}, {self.s_max}, {self.v_max}])\n")

        print(f"\nValues saved to {filename}")
        self.print_values()


def main():
    calibrator = ColorCalibrator()
    calibrator.run()


if __name__ == "__main__":
    main()
