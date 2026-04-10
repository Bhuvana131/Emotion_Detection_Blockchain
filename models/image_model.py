
"""
Image Emotion Model
===================
CNN architecture trained on FER-2013 dataset.
Hyperparameters (filters, dropout, lr) are tuned by the Genetic Algorithm.
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import cv2

try:
    from tensorflow.keras import layers, models, optimizers, callbacks
except ImportError:
    from keras import layers, models, optimizers, callbacks

from config import (IMAGE_INPUT_SIZE, IMAGE_EPOCHS, IMAGE_BATCH_SIZE,
                    IMAGE_MODEL, EMOTIONS, NUM_CLASSES, MODELS_DIR)


# ── Build model ────────────────────────────────────────────────────────────

def build_image_model(num_filters=64, dropout_rate=0.3, learning_rate=0.001):
    model = models.Sequential([
        # Block 1 — input_shape here instead of layers.Input
        layers.Conv2D(num_filters, (3,3), padding="same", activation="relu",
                      input_shape=(*IMAGE_INPUT_SIZE, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(num_filters, (3,3), padding="same", activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(dropout_rate),

        # Block 2
        layers.Conv2D(num_filters * 2, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(num_filters * 2, (3,3), padding="same", activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(dropout_rate),

        # Block 3
        layers.Conv2D(num_filters * 4, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(dropout_rate),

        # Classifier head
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(min(dropout_rate + 0.1, 0.5)),  # capped at 0.5
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Data loading ───────────────────────────────────────────────────────────

def load_fer2013(data_dir):
    X, y = [], []
    fer_dir = os.path.join(data_dir, "fer2013", "train")

    if not os.path.exists(fer_dir):
        print(f"[WARN] FER-2013 not found at {fer_dir}")
        print("       Download from https://www.kaggle.com/datasets/msambare/fer2013")
        print("       Extract into: data/fer2013/train/<emotion>/")
        return None, None

    for label_idx, emotion in enumerate(EMOTIONS):
        emotion_dir = os.path.join(fer_dir, emotion)
        if not os.path.exists(emotion_dir):
            print(f"[WARN] Missing emotion folder: {emotion_dir}")
            continue
        files = os.listdir(emotion_dir)
        print(f"  Loading {emotion:<10} — {len(files)} images")
        for fname in files:
            img_path = os.path.join(emotion_dir, fname)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, IMAGE_INPUT_SIZE)
            X.append(img)
            y.append(label_idx)

    if len(X) == 0:
        print("[ERROR] No images loaded — check folder structure")
        return None, None

    X = np.array(X, dtype=np.float32) / 255.0
    X = X[..., np.newaxis]
    y = tf.keras.utils.to_categorical(y, NUM_CLASSES)
    print(f"[INFO] Total loaded: {len(X)} images")
    return X, y


def preprocess_face(frame):
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    if len(faces) == 0:
        return None, None

    x, y, w, h = faces[0]
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, IMAGE_INPUT_SIZE).astype(np.float32) / 255.0
    face = face[np.newaxis, ..., np.newaxis]   # (1,48,48,1)
    return face, (x, y, w, h)


# ── Training ───────────────────────────────────────────────────────────────

def train_image_model(data_dir, num_filters=64, dropout_rate=0.3,
                      learning_rate=0.001, epochs=IMAGE_EPOCHS,
                      batch_size=IMAGE_BATCH_SIZE, mini=False):
    from config import GA_MINI_EPOCHS

    X, y = load_fer2013(data_dir)
    if X is None:
        return None, 0.0

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42,
        stratify=y.argmax(1)
    )

    model = build_image_model(num_filters, dropout_rate, learning_rate)
    model.summary()

    cb = [
        callbacks.EarlyStopping(
            monitor='val_accuracy', patience=5,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=3, min_lr=1e-7, verbose=1
        ),
        callbacks.ModelCheckpoint(
            IMAGE_MODEL, monitor='val_accuracy',
            save_best_only=True, verbose=1
        ),
    ]

    ep = GA_MINI_EPOCHS if mini else epochs

    try:
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=ep,
            batch_size=batch_size,
            callbacks=cb,
            verbose=1,
        )
        val_acc = max(history.history["val_accuracy"])

    except KeyboardInterrupt:
        print("\n[!] Training interrupted — saving current weights...")
        os.makedirs(MODELS_DIR, exist_ok=True)
        model.save(IMAGE_MODEL.replace('.h5', '_interrupted.h5'))
        print(f"[✓] Saved → {IMAGE_MODEL.replace('.h5', '_interrupted.h5')}")
        return model, 0.0

    print(f"[IMAGE] Best val accuracy: {val_acc:.4f}")
    return model, val_acc


# ── Save / Load ────────────────────────────────────────────────────────────

def save_image_model(model):
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(IMAGE_MODEL)
    print(f"[✓] Image model saved → {IMAGE_MODEL}")


def load_image_model():
    if not os.path.exists(IMAGE_MODEL):
        raise FileNotFoundError(
            f"Image model not found at {IMAGE_MODEL}. "
            "Run train_models.py first."
        )
    model = tf.keras.models.load_model(IMAGE_MODEL)
    print(f"[✓] Image model loaded ← {IMAGE_MODEL}")
    return model


# ── Predict ────────────────────────────────────────────────────────────────

def predict_image_emotion(model, frame):
    face, rect = preprocess_face(frame)
    if face is None:
        return None, None, None

    probs = model.predict(face, verbose=0)[0]
    emotion_label   = EMOTIONS[np.argmax(probs)]
    confidence_dict = {
        e: float(round(p * 100, 2))
        for e, p in zip(EMOTIONS, probs)
    }
    return emotion_label, confidence_dict, rect