Hand Boundary Detector — Harsh Pal
Prototype for Arvyax internship assignment (camera-based hand → virtual boundary POC).

What this does
- Real-time fingertip/hand detection using classical CV (no MediaPipe/OpenPose).
- Draws a virtual rectangle boundary on the screen.
- Classifies interaction states: SAFE, WARNING, DANGER.
- Displays clear overlay text "DANGER DANGER" in the DANGER state.
- Target FPS: ≥ 8 on CPU. Tested ~30–40 FPS on my laptop at 640×480.

Files
- `hand_boundary_detector_calib.py` — main script (press `c` to calibrate fingertip color).
- `requirements.txt` — Python dependencies.
- `demo.mp4` — recorded demo showing SAFE → WARNING → DANGER.
- `report.pdf` — short one-page report (algorithm, limitations, how to run).
- `screenshots/` — three sample frames (safe.png, warning.png, danger.png).

How to run
1. Install Python 3.8+.
2. Create a virtual environment (optional): `python -m venv venv && venv\Scripts\activate` (Windows) or `source venv/bin/activate` (mac/Linux).
3. Install requirements: `pip install -r requirements.txt`
4. Run: `python hand_boundary_detector_calib.py`
5. Calibrate (recommended): place a fingertip inside the small green calibration box on screen and press `c`. Then test SAFE → WARNING → DANGER by moving your hand close to the white rectangle.

Notes & Tips
- Best with good front lighting and a simple background.
- If FPS < 8, lower resolution at top of script (FRAME_WIDTH / FRAME_HEIGHT).
- This solution intentionally uses YCrCb + HSV color ranges, convexity defects, and a face-mask to avoid false detection.

License
MIT (feel free to change or remove)

Contact
Harsh Pal — harshu782828@gmail.com
GitHub: https://github.com/Harrshh11
