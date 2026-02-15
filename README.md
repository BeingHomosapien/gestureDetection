# Marker-Based Gesture Recognition System

A computer vision system that recognizes hand gestures using colored markers on fingertips, inspired by Pranav Mistry's Sixth Sense project.

## Features

- **Multi-color marker detection** (Blue, Green, Yellow, Purple)
- **Real-time gesture recognition** based on marker positions
- **Motion gesture detection** (Swipe left/right/up/down)
- **Static gesture recognition**:
  - Point (1 marker)
  - Peace/Pinch/Spread (2 markers)
  - Three Extended/Triangle (3 markers)
  - Open Palm/Closed Hand (4 markers - all colors)

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Prepare colored markers:
   - Use bright colored caps, stickers, or tape on your fingertips
   - Recommended colors: Blue, Green, Yellow, Purple
   - Ensure good contrast with background and skin tone
   - Avoid red markers (too similar to skin tones)

## Usage

### Basic Marker Detection

Test if your markers are being detected:
```bash
python marker_detector.py
```

**Controls:**
- `q` - Quit the application
- `c` - Calibrate colors (placeholder for future feature)

### Gesture Recognition

Run the full gesture recognition system:
```bash
python gesture_recognizer.py
```

**Controls:**
- `q` - Quit the application
- `s` - Toggle connection lines between markers

## Troubleshooting

### Markers not being detected?

1. **Lighting**: Ensure good, even lighting on your hand
2. **Color values**: You may need to adjust HSV color ranges in `marker_detector.py`
3. **Marker size**: Markers should be at least 1-2 cm in diameter
4. **Distance**: Stay 30-60 cm from the camera

### Adjusting color ranges:

Edit the `color_ranges` dictionary in `MarkerDetector.__init__()`:
```python
self.color_ranges = {
    'blue': {
        'lower': np.array([100, 150, 70]),  # Adjust these values
        'upper': np.array([130, 255, 255])
    }
}
```

HSV ranges:
- Hue: 0-180 (color)
- Saturation: 0-255 (color intensity)
- Value: 0-255 (brightness)

## Next Steps

- [ ] Add color calibration tool
- [ ] Implement more complex gestures
- [ ] Add gesture recording and training
- [ ] Integrate with sign language recognition
- [ ] Add gesture-to-action mapping
- [ ] Build virtual drawing interface
- [ ] Add gesture history visualization

## How it Works

1. **Marker Detection**: Uses HSV color space to detect colored markers
2. **Position Tracking**: Tracks marker centroids over time
3. **Gesture Recognition**: Analyzes marker positions, distances, and angles
4. **Motion Detection**: Detects movement patterns in marker trails

## Tips

- Maximum 4 markers can be detected (one per color)
- Start with 2-3 markers to test the system
- Use markers with distinct, saturated colors
- Avoid wearing clothing with similar colors to your markers
- Use a plain background for better detection
- Keep your hand in frame and well-lit
- Suggested finger mapping: Blue=Thumb, Green=Index, Yellow=Middle, Purple=Ring
