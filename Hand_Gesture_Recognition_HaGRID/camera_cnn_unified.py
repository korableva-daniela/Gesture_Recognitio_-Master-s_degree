
# camera_cnn_unified.py
"""
Camera module for CNN-based gesture recognition.
Uses explicit model path and simple hand detection.
"""

import cv2
import numpy as np
from tensorflow import keras
from collections import deque, Counter
import os


# ============================================================
# CONFIGURATION
# ============================================================
CONFIDENCE_THRESHOLD = 0.6
STABILITY_THRESHOLD = 0.7
BUFFER_SIZE = 10
MIN_BUFFER = 5
ROI_SIZE = 280
HAND_AREA_RATIO_MIN = 0.15
HAND_AREA_RATIO_MAX = 0.8

MODEL_PATH = 'models/best_model_20260517-174431.keras'


# ============================================================
# MODEL LOADING
# ============================================================
def load_model(model_path):
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        print("\nAvailable models in models/:")
        if os.path.exists('models'):
            model_files = [f for f in os.listdir('models') if f.endswith('.keras')]
            if model_files:
                for f in sorted(model_files):
                    size_mb = os.path.getsize(f'models/{f}') / (1024 * 1024)
                    print(f"  {f} ({size_mb:.1f} MB)")
            else:
                print("  No .keras files found")
        else:
            print("  models/ directory not found")
        print(f"\nSpecify the correct path in MODEL_PATH variable")
        return None

    print("=" * 60)
    print("LOADING MODEL")
    print("=" * 60)
    print(f"Path: {model_path}")
    print(f"Size: {os.path.getsize(model_path) / (1024 * 1024):.1f} MB")

    model = keras.models.load_model(model_path)
    print("Model loaded successfully")
    print(f"  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")

    return model


# ============================================================
# GESTURE MAPPING
# ============================================================
GESTURE_NAMES = {
    0: "PALM", 1: "L", 2: "FIST", 3: "FIST_MOVED", 4: "THUMB",
    5: "INDEX", 6: "OK", 7: "PALM_MOVED", 8: "C", 9: "DOWN"
}


# ============================================================
# IMAGE PREPROCESSING
# ============================================================
def preprocess_roi(roi, target_shape, target_channels):
    if roi.size == 0:
        return None

    resized = cv2.resize(roi, target_shape)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    normalized = gray.astype(np.float32) / 255.0

    if target_channels == 1:
        normalized = np.expand_dims(normalized, axis=-1)

    return np.expand_dims(normalized, axis=0)


# ============================================================
# HAND DETECTION
# ============================================================
def detect_hand(roi):
    if roi.size == 0:
        return False, 0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_area = roi.shape[0] * roi.shape[1]

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        hand_ratio = area / total_area
        has_hand = HAND_AREA_RATIO_MIN < hand_ratio < HAND_AREA_RATIO_MAX
        fill_percent = hand_ratio * 100
        return has_hand, fill_percent

    return False, 0


# ============================================================
# MAIN LOOP
# ============================================================
def main():
    model = load_model(MODEL_PATH)
    if model is None:
        return

    expected_shape = model.input_shape[1:3]
    expected_channels = model.input_shape[-1]
    num_classes = model.output_shape[-1]

    if num_classes != 10:
        print(f"Warning: model expects {num_classes} classes instead of 10")
    else:
        print(f"Number of classes: {num_classes}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n" + "=" * 60)
    print("CAMERA READY")
    print("=" * 60)
    print("CONTROLS:")
    print("  'q' - quit")
    print("  'r' - reset buffer")
    print("  'd' - toggle details")
    print("=" * 60)

    prediction_buffer = deque(maxlen=BUFFER_SIZE)
    current_gesture = "---"
    current_confidence = 0
    show_details = True

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        x1 = w // 2 - ROI_SIZE // 2
        y1 = h // 2 - ROI_SIZE // 2
        x2 = x1 + ROI_SIZE
        y2 = y1 + ROI_SIZE

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, "HAND AREA", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        roi = frame[y1:y2, x1:x2]

        if roi.size > 0:
            has_hand, fill_percent = detect_hand(roi)

            fill_color = (0, 255, 0) if has_hand else (0, 0, 255)
            cv2.putText(frame, f"Fill: {fill_percent:.1f}%", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, fill_color, 2)

            if has_hand:
                input_data = preprocess_roi(roi, expected_shape, expected_channels)

                if input_data is not None:
                    predictions = model.predict(input_data, verbose=0)[0]
                    class_id = np.argmax(predictions)
                    confidence = predictions[class_id]

                    if confidence > CONFIDENCE_THRESHOLD:
                        prediction_buffer.append(class_id)

                        if len(prediction_buffer) >= MIN_BUFFER:
                            counter = Counter(prediction_buffer)
                            most_common = counter.most_common(1)[0]
                            stability = most_common[1] / len(prediction_buffer)

                            if stability >= STABILITY_THRESHOLD:
                                gesture = GESTURE_NAMES.get(most_common[0], "?")
                                current_gesture = gesture
                                current_confidence = confidence
                    else:
                        if confidence < 0.3:
                            prediction_buffer.clear()

                    if current_gesture != "---" and current_confidence > 0.7:
                        if current_confidence > 0.85:
                            result_color = (0, 255, 0)
                        else:
                            result_color = (0, 255, 255)
                        cv2.putText(frame, current_gesture, (w // 2 - 100, h - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, result_color, 4)
                        cv2.putText(frame, f"{current_confidence:.1%}", (w // 2 - 60, h - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, result_color, 2)
                    else:
                        cv2.putText(frame, "WAITING", (w // 2 - 80, h - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3)

                    cv2.putText(frame, f"Current: {GESTURE_NAMES.get(class_id, '?')}", (10, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 125),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                    if show_details:
                        y_offset = 160
                        cv2.putText(frame, "TOP-3:", (10, y_offset),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                        top3 = np.argsort(predictions)[-3:][::-1]
                        for i, idx in enumerate(top3):
                            y_offset += 22
                            name = GESTURE_NAMES.get(idx, f"CLS{idx}")
                            prob = predictions[idx]
                            detail_color = (0, 255, 0) if idx == class_id else (150, 150, 150)
                            cv2.putText(frame, f"{i + 1}. {name}: {prob:.2f}", (10, y_offset),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, detail_color, 1)
            else:
                cv2.putText(frame, "NO HAND", (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                prediction_buffer.clear()
                current_gesture = "---"
                current_confidence = 0

        cv2.putText(frame, f"Buffer: {len(prediction_buffer)}/{BUFFER_SIZE}", (w - 150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, "CNN 3-BLOCK MODE", (w - 150, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        cv2.imshow("Gesture Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            prediction_buffer.clear()
            current_gesture = "---"
            current_confidence = 0
            print("Buffer reset")
        elif key == ord('d'):
            show_details = not show_details
            print(f"Details: {'ON' if show_details else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    print("\nProgram finished")


if __name__ == "__main__":
    main()
