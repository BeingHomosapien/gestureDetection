# Calibrated Color Values

This folder stores your calibrated HSV color ranges for marker detection.

## Files

When you run the color calibrator (`python color_calibrator.py`) and press 's' to save, the calibrated values will be saved here as:

- `calibrated_red.txt`
- `calibrated_blue.txt`
- `calibrated_green.txt`
- `calibrated_yellow.txt`
- `calibrated_purple.txt`

## Usage

After calibrating your markers:

1. Open the saved `.txt` file for your color
2. Copy the HSV values
3. Paste them into `marker_detector.py` in the `color_ranges` dictionary

## Example

If `calibrated_red.txt` contains:
```
Color: red
Lower: np.array([0, 150, 80])
Upper: np.array([10, 255, 255])
```

Update `marker_detector.py`:
```python
self.color_ranges = {
    'red': {
        'lower': np.array([0, 150, 80]),
        'upper': np.array([10, 255, 255])
    },
    ...
}
```

## Tips

- Recalibrate if you change lighting conditions
- Save separate calibrations for different environments (indoor/outdoor)
- Keep backups of well-working calibrations
