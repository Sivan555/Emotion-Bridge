"""Real-time webcam emotion detection."""

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

CNN_MODEL_PATH = PROJECT_ROOT / "models" / "baseline_cnn.keras"
MOBILENET_MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2.keras"

CNN_IMAGE_SIZE = (48, 48)
MOBILENET_IMAGE_SIZE = (224, 224)

SMOOTHING_FRAMES = 5


def parse_arguments():
    """Read command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Detect facial emotions using a webcam."
    )

    parser.add_argument(
        "--model",
        choices=["cnn", "mobilenet"],
        default="cnn",
        help="Model to use for prediction.",
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam index. Default is 0.",
    )

    return parser.parse_args()


def get_model_path(model_name):
    """Return the model path for the selected model."""

    if model_name == "mobilenet":
        return MOBILENET_MODEL_PATH

    return CNN_MODEL_PATH


def preprocess_face(face, model_name):
    """Prepare a detected face for the selected model."""

    if model_name == "mobilenet":
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, MOBILENET_IMAGE_SIZE)
        face_array = np.asarray(face_resized, dtype=np.float32)
        face_array = preprocess_input(face_array)
    else:
        face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_gray, CNN_IMAGE_SIZE)
        face_array = np.asarray(face_resized, dtype=np.float32)
        face_array = face_array / 255.0
        face_array = np.expand_dims(face_array, axis=-1)

    face_array = np.expand_dims(face_array, axis=0)

    return face_array


def draw_prediction(frame, emotion, confidence, x, y, width, height):
    """Draw the face box, emotion, and confidence on the frame."""

    box_color = (0, 255, 0)

    cv2.rectangle(
        frame,
        (x, y),
        (x + width, y + height),
        box_color,
        2,
    )

    label = f"{emotion}: {confidence * 100:.1f}%"

    label_y = y - 10 if y > 40 else y + height + 25

    cv2.putText(
        frame,
        label,
        (x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        box_color,
        2,
        cv2.LINE_AA,
    )


def main():
    """Run real-time webcam emotion detection."""

    args = parse_arguments()

    model_path = get_model_path(args.model)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file was not found: {model_path}"
        )

    print(f"Loading {args.model} model from:")
    print(model_path)

    model = load_model(model_path)

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    face_detector = cv2.CascadeClassifier(cascade_path)

    if face_detector.empty():
        raise RuntimeError("Unable to load the face detector.")

    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        raise RuntimeError(
            f"Unable to open webcam with index {args.camera}."
        )

    prediction_history = deque(maxlen=SMOOTHING_FRAMES)

    print("Webcam started.")
    print("Press 'q' or Esc to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Unable to read a frame from the webcam.")
                break

            frame = cv2.flip(frame, 1)

            gray_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY,
            )

            faces = face_detector.detectMultiScale(
                gray_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )

            if len(faces) == 0:
                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            for x, y, width, height in faces:
                face = frame[y:y + height, x:x + width]

                if face.size == 0:
                    continue

                processed_face = preprocess_face(
                    face,
                    args.model,
                )

                probabilities = model.predict(
                    processed_face,
                    verbose=0,
                )[0]

                prediction_history.append(probabilities)

                average_probabilities = np.mean(
                    prediction_history,
                    axis=0,
                )

                predicted_index = int(
                    np.argmax(average_probabilities)
                )

                emotion = CLASS_NAMES[predicted_index]
                confidence = float(
                    average_probabilities[predicted_index]
                )

                draw_prediction(
                    frame,
                    emotion,
                    confidence,
                    x,
                    y,
                    width,
                    height,
                )

            cv2.imshow(
                "Emotion Bridge - Real-Time Emotion Detection",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Webcam stopped.")


if __name__ == "__main__":
    main()