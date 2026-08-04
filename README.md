# Self-Driving Car — Behavioral Cloning

A convolutional neural network that learns to drive by watching me drive.
Trained on camera + steering data from the Udacity Self-Driving Car Simulator,
then deployed back into the simulator to drive fully autonomously.

**Live demo:** [your-vercel-link-here]

## How it works

1. **Record** — drove manual laps in the simulator; center/left/right camera
   images and steering angle logged every frame to `driving_log.csv`.
2. **Balance & clean** — steering angles were histogram-balanced to remove
   straight-driving bias, and rows pointing to missing/corrupt frames were dropped.
3. **Augment** — random zoom, pan, brightness, and horizontal flip applied on
   the fly during training so the model generalizes past the recorded laps.
4. **Train** — an NVIDIA-style CNN trained on an RTX 2070 via WSL2 + CUDA.
5. **Drive** — `drive.py` streams live camera frames from the simulator over
   a socket connection and sends back predicted steering angle + throttle in
   real time.

## Model architecture

Based on NVIDIA's 2016 end-to-end self-driving paper:

- Input: 200×66 YUV image (cropped, blurred, normalized)
- 5 convolutional layers (24 → 36 → 48 → 64 → 64 filters)
- Dropout after conv block and between dense layers
- 4 fully connected layers (100 → 50 → 10 → 1)
- Output: a single steering angle

Trained for 50 epochs with the Adam optimizer and MSE loss.

## Tech stack

- **Model:** TensorFlow / Keras 3
- **Image processing:** OpenCV, imgaug
- **Simulator bridge:** Flask + Socket.IO (`drive.py`)
- **Training environment:** WSL2 + CUDA (NVIDIA RTX 2070)
- **Simulator:** Udacity Self-Driving Car Simulator

## Files

| File | Description |
|---|---|
| `SelfDrivingCar_GPU_Training.ipynb` | Full training notebook — data pipeline, model, training run |
| `drive.py` | Connects the trained model to the simulator for autonomous driving |
| `index.html` | This project's portfolio/demo page |

## Run it yourself

1. Train the model using the notebook (or use the included `model.h5`)
2. Launch the Udacity simulator in **Autonomous Mode**
3. Run:
   ```bash
   python drive.py
   ```
4. The car starts driving itself.
