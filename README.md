# Hand Raise & Gesture Detection Using MediaPipe + OpenCV

This project uses MediaPipe Pose and MediaPipe Hands to detect when a user raises their hand and when they perform a specific tribute-style hand gesture (index, middle, and ring fingers up; thumb and pinky down). The script displays a side-by-side view of the raw webcam feed and an annotated version showing detected poses and hands.

🚀 Features

Live webcam pose detection

Hand raise detection

Uses wrist and nose positions to determine if a hand is raised above the head

Tribute gesture detection

Index, middle, ring fingers raised

Thumb and pinky lowered

Triggered only when a hand is also raised

Landmark drawing for both pose and hand models

Side-by-side visualization of raw and annotated frames

📦 Requirements

Install dependencies with:

pip install opencv-python mediapipe numpy


You need a working webcam for live capture.

▶️ How to Run

Run the script:

python your_script_name.py


Quit the program at any time by pressing:

q

🧠 How It Works
1. Pose Detection (Upper Body / Hand Raise)

The script checks:

wrist_y (higher wrist)

nose_y

If:

wrist_y < nose_y


Then the hand is detected as raised above the head.

The message "Hand Raised" appears on the left frame.

2. Hand Gesture Detection

MediaPipe Hands detects landmarks for each hand. The script extracts fingertips:

Index

Middle

Ring

Pinky

Thumb
(plus PIP/MCP references)

The gesture is validated if:

Index, middle, ring fingertips are above thumb & pinky

Thumb and pinky are bent/lower

The person’s wrist is already above their nose

If confirmed, the script displays:

"We have a tribute as a volunteer!"

🖼️ Visualization

The output window shows two frames:

Left (raw)	Right (annotated)
Camera feed	Pose & hand landmarks + messages
