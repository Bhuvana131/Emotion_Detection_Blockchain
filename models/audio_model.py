
"""
Audio Emotion Model
===================
LSTM model using MFCC features, trained on RAVDESS dataset.
Hyperparameters tuned by the Genetic Algorithm.
"""

import os
import glob
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except ImportError:
    SOUNDDEVICE_AVAILABLE = False
    print("[WARN] sounddevice not installed — live recording disabled.")
    print("       Fix: pip install sounddevice")

try:
    from tensorflow.keras import layers, models, optimizers, callbacks
except ImportError:
    from keras import layers, models, optimizers, callbacks

from config import (AUDIO_SAMPLE_RATE, AUDIO_DURATION, AUDIO_N_MFCC,
                    AUDIO_EPOCHS, AUDIO_BATCH_SIZE, AUDIO_MODEL,
                    EMOTIONS, NUM_CLASSES, MODELS_DIR)

MAX_LEN = 130   # fixed time frames for LSTM input


# ── MFCC feature extraction ────────────────────────────────────────────────

def extract_mfcc(audio_path=None, y=None, sr=None):
    """
    Extract MFCC features from a file path or raw audio array.
    Returns shape (MAX_LEN, AUDIO_N_MFCC) — time-first for LSTM.
    """
    if audio_path is not None:
        y, sr = librosa.load(
            audio_path,
            sr=AUDIO_SAMPLE_RATE,
            duration=AUDIO_DURATION
        )

    if y is None or sr is None:
        raise ValueError("Provide either audio_path or both y and sr")

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=AUDIO_N_MFCC)
    mfcc = librosa.util.fix_length(mfcc, size=MAX_LEN, axis=1)
    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-9)
    return mfcc.T    # (MAX_LEN, AUDIO_N_MFCC)


# ── Build model ────────────────────────────────────────────────────────────

def build_audio_model(lstm_units=128, dropout_rate=0.3, learning_rate=0.001):
    """
    Bidirectional LSTM for sequence classification.
    input_shape set directly on first layer — avoids TF 2.16 Sequential bug.
    """
    model = models.Sequential([
        # ✅ input_shape on first layer instead of layers.Input()
        layers.Bidirectional(
            layers.LSTM(lstm_units, return_sequences=True),
            input_shape=(MAX_LEN, AUDIO_N_MFCC)
        ),
        layers.Dropout(dropout_rate),

        layers.Bidirectional(layers.LSTM(lstm_units // 2)),
        layers.Dropout(dropout_rate),

        layers.Dense(128, activation="relu"),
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


# ── RAVDESS emotion mapping ────────────────────────────────────────────────

RAVDESS_MAP = {
    "01": "neutral",
    "02": "neutral",    # calm → neutral
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}


# ── Data loading ───────────────────────────────────────────────────────────

def load_ravdess(data_dir):
    """
    Loads RAVDESS from: data/ravdess/Actor_*/*.wav
    Download: https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio
    Extract into: data/ravdess/Actor_01/ ... Actor_24/
    """
    ravdess_dir = os.path.join(data_dir, "ravdess")
    wav_files   = glob.glob(
        os.path.join(ravdess_dir, "**", "*.wav"), recursive=True
    )

    if not wav_files:
        print(f"[WARN] RAVDESS not found at {ravdess_dir}")
        print("       Download from https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio")
        print("       Extract into: data/ravdess/Actor_01/ ... Actor_24/")
        return None, None

    X, y = [], []
    skipped = 0

    for fpath in wav_files:
        parts = os.path.basename(fpath).split("-")
        if len(parts) < 3:
            skipped += 1
            continue

        emotion_code = parts[2]
        emotion      = RAVDESS_MAP.get(emotion_code)

        if emotion not in EMOTIONS:
            skipped += 1
            continue

        try:
            feat = extract_mfcc(audio_path=fpath)
            X.append(feat)
            y.append(EMOTIONS.index(emotion))
        except Exception as e:
            print(f"[WARN] Skipping {os.path.basename(fpath)}: {e}")
            skipped += 1

    if len(X) == 0:
        print("[ERROR] No audio samples loaded — check folder structure")
        return None, None

    print(f"[INFO] Loaded  : {len(X)} audio samples")
    print(f"[INFO] Skipped : {skipped} files")

    X = np.array(X, dtype=np.float32)
    y = tf.keras.utils.to_categorical(y, NUM_CLASSES)
    return X, y


# ── Training ───────────────────────────────────────────────────────────────

def train_audio_model(data_dir, lstm_units=128, dropout_rate=0.3,
                      learning_rate=0.001, epochs=AUDIO_EPOCHS,
                      batch_size=AUDIO_BATCH_SIZE, mini=False):
    from config import GA_MINI_EPOCHS

    X, y = load_ravdess(data_dir)
    if X is None:
        return None, 0.0

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15,
        random_state=42,
        stratify=y.argmax(1)
    )

    model = build_audio_model(lstm_units, dropout_rate, learning_rate)
    model.summary()

    cb = [
        callbacks.EarlyStopping(
            monitor='val_accuracy', patience=6,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=3, min_lr=1e-7, verbose=1
        ),
        callbacks.ModelCheckpoint(
            AUDIO_MODEL, monitor='val_accuracy',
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
        save_path = AUDIO_MODEL.replace('.h5', '_interrupted.h5')
        model.save(save_path)
        print(f"[✓] Saved → {save_path}")
        return model, 0.0

    print(f"[AUDIO] Best val accuracy: {val_acc:.4f}")
    return model, val_acc


# ── Save / Load ────────────────────────────────────────────────────────────

def save_audio_model(model):
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(AUDIO_MODEL)
    print(f"[✓] Audio model saved → {AUDIO_MODEL}")


def load_audio_model():
    if not os.path.exists(AUDIO_MODEL):
        raise FileNotFoundError(
            f"Audio model not found at {AUDIO_MODEL}. "
            "Run train_models.py first."
        )
    model = tf.keras.models.load_model(AUDIO_MODEL)
    print(f"[✓] Audio model loaded ← {AUDIO_MODEL}")
    return model


# ── Live recording + prediction ────────────────────────────────────────────

def record_audio(duration=AUDIO_DURATION, sr=AUDIO_SAMPLE_RATE):
    """Records `duration` seconds from default mic. Returns (y, sr)."""
    if not SOUNDDEVICE_AVAILABLE:
        raise RuntimeError("sounddevice not installed. Run: pip install sounddevice")

    print(f"[AUDIO] Recording {duration}s … speak now!")
    recording = sd.rec(
        int(duration * sr),
        samplerate=sr,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    print("[AUDIO] Recording complete.")
    return recording.flatten(), sr


def predict_audio_emotion(model, audio_array=None, audio_path=None):
    """
    Predict from a live recording array or a .wav file path.
    Returns (emotion_label, confidence_dict).
    """
    if audio_array is not None:
        feat = extract_mfcc(y=audio_array, sr=AUDIO_SAMPLE_RATE)
    elif audio_path is not None:
        feat = extract_mfcc(audio_path=audio_path)
    else:
        raise ValueError("Provide audio_array or audio_path")

    feat  = feat[np.newaxis, ...]           # (1, MAX_LEN, AUDIO_N_MFCC)
    probs = model.predict(feat, verbose=0)[0]

    emotion_label   = EMOTIONS[np.argmax(probs)]
    confidence_dict = {
        e: float(round(p * 100, 2))
        for e, p in zip(EMOTIONS, probs)
    }
    return emotion_label, confidence_dict