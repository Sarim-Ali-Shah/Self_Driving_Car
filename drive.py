import os
import socketio
import eventlet
import numpy as np
from flask import Flask
import base64
from io import BytesIO
from PIL import Image
import cv2

# ============================================================
# Keras 3 import (matches the training notebook's Keras 3 setup)
# ============================================================
from keras.models import load_model

sio = socketio.Server(async_mode='eventlet')
app = Flask(__name__)

speed_limit = 30  # max target speed the car will try to maintain


# ============================================================
# Preprocessing — MUST exactly match img_preprocess() used in training
# (crop sky/hood -> YUV -> blur -> resize 200x66 -> normalize 0-1)
# ============================================================
def img_preprocess(img):
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255
    return img


@sio.on('telemetry')
def telemetry(sid, data):
    speed = float(data['speed'])
    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)
    image = img_preprocess(image)
    image = np.array([image])  # add batch dimension -> shape (1, 66, 200, 3)

    steering_angle = float(model.predict(image, verbose=0)[0][0])
    throttle = 1.0 - speed / speed_limit

    print(f"steering={steering_angle:.4f}  throttle={throttle:.4f}  speed={speed:.2f}")
    send_control(steering_angle, throttle)


@sio.on('connect')
def connect(sid, environ):
    print('Connected to simulator')
    send_control(0, 0)


def send_control(steering_angle, throttle):
    sio.emit('steer', data={
        'steering_angle': str(steering_angle),
        'throttle': str(throttle),
    })


if __name__ == '__main__':
    # ============================================================
    # EDIT THIS PATH if model.h5 is somewhere else.
    # This matches where the training notebook (Cell 19) saved it:
    # ML FINAL PROJECT/model.h5  (one level above beta_simulator_windows)
    # ============================================================
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.h5")
    print(f"Loading model from: {model_path}")

    # compile=False skips reconstructing the saved loss/optimizer config, which
    # triggers a known Keras 3 bug when loading legacy .h5 files ("Could not
    # deserialize 'keras.metrics.mse'"). We only need .predict() here, not
    # .fit(), so the compile info isn't needed anyway.
    model = load_model(model_path, compile=False)

    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)
