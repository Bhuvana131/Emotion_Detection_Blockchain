
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR        = os.path.join(BASE_DIR, "data")
MODELS_DIR      = os.path.join(BASE_DIR, "models")
IMAGE_MODEL     = os.path.join(MODELS_DIR, "image_emotion_model.h5")
AUDIO_MODEL     = os.path.join(MODELS_DIR, "audio_emotion_model.h5")
GA_BEST_PARAMS  = os.path.join(MODELS_DIR, "ga_best_params.json")

# ── Emotion labels (shared across image + audio) ───────────────────────────
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES = len(EMOTIONS)

# ── Image model defaults (overridden by GA) ────────────────────────────────
IMAGE_INPUT_SIZE  = (48, 48)
IMAGE_BATCH_SIZE  = 64
IMAGE_EPOCHS      = 30

# ── Audio model defaults (overridden by GA) ────────────────────────────────
AUDIO_SAMPLE_RATE  = 22050
AUDIO_DURATION     = 3        # seconds
AUDIO_N_MFCC       = 40
AUDIO_BATCH_SIZE   = 32
AUDIO_EPOCHS       = 40

# ── Genetic Algorithm ──────────────────────────────────────────────────────
GA_POPULATION    = 10     # keep small for speed; increase to 20 for accuracy
GA_GENERATIONS   = 8
GA_CROSSOVER     = 0.7
GA_MUTATION      = 0.2
GA_MINI_EPOCHS   = 5      # epochs per fitness evaluation (fast eval)

# ── Fusion weights (image vs audio) ──────────────────────────────────────
FUSION_IMAGE_WEIGHT = 0.6
FUSION_AUDIO_WEIGHT = 0.4

# ── Blockchain ────────────────────────────────────────────────────────────
GANACHE_URL          = "http://127.0.0.1:7545"
CONTRACT_BUILD_FILE  = os.path.join(BASE_DIR, "blockchain", "EmotionLog.json")

# ── Flask ─────────────────────────────────────────────────────────────────
FLASK_HOST  = "0.0.0.0"
FLASK_PORT  = 5000
FLASK_DEBUG = True