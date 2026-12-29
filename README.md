# MintFrame — prototype

A cross-platform Python prototype for desktop capture and optical-flow frame interpolation.

## Install

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

python -m pip install -r requirements.txt
python mintframe.py
```

## Platform notes

- **Windows 10/11:** MSS captures the selected display.
- **Linux X11:** MSS usually works.
- **Linux Wayland:** direct capture may be blocked. A future backend should use the XDG Desktop Portal + PipeWire. This prototype may fail or return a black image depending on the compositor.
- **macOS Intel / Apple Silicon:** grant the app/terminal Screen Recording permission in System Settings → Privacy & Security → Screen Recording. Intel Macs use the same CPU-based OpenCV path; the processing resolution can be lowered in the UI.

## Important limitations

- This is a preview prototype, not a system-wide frame-rate multiplier and not a DLSS/FSR replacement.
- It captures a display and shows interpolated frames in its own preview window. Put the preview on a second monitor to avoid capturing the preview recursively.
- The optical-flow interpolation is approximate. Occlusions, HUD elements, fast motion and scene cuts can cause artifacts.
- The FPS counter measures preview presentation, not the game's actual FPS.
- The prototype does not inject frames into a game or alter the monitor's refresh pipeline.
