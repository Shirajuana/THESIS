import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

# ── CONFIG ────────────────────────────────────────────────────────────────
MODEL_PATH   = "fsl_letters_best.keras"
IMG_SIZE     = 224
CLASS_NAMES  = [chr(i) for i in range(ord("A"), ord("Z") + 1)]  # A–Z
CONF_THRESH  = 0.65   # only accept prediction above this confidence
DEBOUNCE_SEC = 1.0    # seconds before the same letter can be added again
# ─────────────────────────────────────────────────────────────────────────

model = tf.keras.models.load_model(MODEL_PATH)

# MediaPipe hand detector — detects landmarks and gives us a bounding box
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    static_image_mode       = False,
    max_num_hands           = 1,
    min_detection_confidence = 0.6,
    min_tracking_confidence  = 0.5,
)
mp_draw = mp.solutions.drawing_utils

text_buffer  = ""
last_added   = 0.0
last_letter  = ""

cap = cv2.VideoCapture(0)
print("Controls:  S = add letter | SPACE = space | D = delete | C = clear | Q = quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame   = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ── HAND DETECTION ────────────────────────────────────────────────────
    results = hands.process(rgb)

    pred_label = "–"
    confidence = 0.0
    roi_display = None

    if results.multi_hand_landmarks:
        lm = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        # Compute bounding box from landmarks with 20px padding
        xs = [p.x * w for p in lm.landmark]
        ys = [p.y * h for p in lm.landmark]
        pad = 20
        x1 = max(0, int(min(xs)) - pad)
        y1 = max(0, int(min(ys)) - pad)
        x2 = min(w, int(max(xs)) + pad)
        y2 = min(h, int(max(ys)) + pad)

        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            roi_resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
            roi_rgb     = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2RGB)
            roi_array   = np.expand_dims(roi_rgb.astype("float32"), axis=0)

            preds      = model.predict(roi_array, verbose=0)[0]
            pred_idx   = int(np.argmax(preds))
            confidence = float(preds[pred_idx])
            pred_label = CLASS_NAMES[pred_idx] if confidence >= CONF_THRESH else "?"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 180), 2)

    # ── HUD ───────────────────────────────────────────────────────────────
    overlay_color = (0, 220, 120) if confidence >= CONF_THRESH else (100, 100, 100)
    cv2.putText(frame,
                f"Sign: {pred_label}  ({confidence:.0%})",
                (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, overlay_color, 2)
    cv2.putText(frame,
                f"Text: {text_buffer}|",
                (20, 86), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame,
                "S=add  SPACE=space  D=del  C=clear  Q=quit",
                (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.imshow("FSL Letter Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s") and pred_label not in ("–", "?"):
        text_buffer += pred_label
    elif key == ord(" "):
        text_buffer += " "
    elif key == ord("d"):
        text_buffer = text_buffer[:-1]
    elif key == ord("c"):
        text_buffer = ""
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
