
import cv2
import numpy as np

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

HAND_AREA_RATIO_MIN = 0.10
HAND_AREA_RATIO_MAX = 0.9

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    roi_size = 280
    x1 = w // 2 - roi_size // 2
    y1 = h // 2 - roi_size // 2
    roi = frame[y1:y1 + roi_size, x1:x1 + roi_size]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_area = roi.shape[0] * roi.shape[1]

    has_hand = False
    hand_ratio = 0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        hand_ratio = area / total_area
        has_hand = HAND_AREA_RATIO_MIN < hand_ratio < HAND_AREA_RATIO_MAX
        cv2.drawContours(roi, [largest], -1, (0, 255, 0), 2)

    cv2.putText(frame, f"Fill: {hand_ratio:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if has_hand else (0, 0, 255), 2)
    cv2.putText(frame, "HAND" if has_hand else "NO HAND", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0) if has_hand else (0, 0, 255), 2)

    cv2.imshow('Test', frame)
    cv2.imshow('Thresh', thresh)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()