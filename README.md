# Finger-Gun

Point a finger gun at your webcam, drop your thumb, and it goes "pew".

My first machine vision project (October 2026). Google's MediaPipe hand landmarker finds 21 points per hand,
and the gesture logic is joint-angle rules written on top of them. Nothing is trained here.

## How it works

- OpenCV reads the camera; MediaPipe returns 3D hand landmarks for up to two hands.
- Each finger is straight or curled depending on the angles at its middle joints.
- Single barrel: index straight, other three curled. Double barrel: index and middle straight.
- The thumb is the trigger: armed above 155 degrees at its last joint, fires below 153 degrees, with a 0.1 s
  cooldown. Each hand has its own state.
- The sound is synthesised in code (a tone falling from 1,700 Hz to 250 Hz).

## Run it

```bash
pip install opencv-python mediapipe numpy pygame
python finger_gun.py
```

`finger_gun.py` is the current version. The other scripts are earlier versions and camera tests.

## Limits

Thresholds were tuned by hand on one person, one camera and one room. False triggers and missed shots have
not been measured.

## Licence

The code is MIT licensed, see [LICENSE](LICENSE). `hand_landmarker.task` is Google's MediaPipe hand landmarker
model, distributed under Apache 2.0.
