# AI Gesture-Controlled Smart Desktop Assistant

Control your entire desktop with hand gestures — virtual mouse, air-drawn
app launcher, virtual keyboard, volume/brightness control, air drawing,
screenshots, and presentation mode. Built with Python, OpenCV & MediaPipe.

> Work in progress — being built phase by phase. See build order below.

## Build order
1. core/hand_tracker.py  (foundation — build & test first)
2. modules/virtual_mouse.py
3. modules/volume_brightness.py
4. modules/air_drawing.py
5. modules/app_launcher.py
6. modules/virtual_keyboard.py
7. modules/screenshot.py + modules/presentation.py
8. gui/app_gui.py + main.py

## Setup
```bash
pip install -r requirements.txt
python core/hand_tracker.py   # test the foundation
```
