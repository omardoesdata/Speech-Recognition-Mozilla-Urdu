# src/config.py
from pathlib import Path

# ── Paths ─────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent.parent
DATA_DIR       = BASE_DIR / "data"
RAW_DIR        = DATA_DIR / "raw"
PROCESSED_DIR  = DATA_DIR / "processed"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
LOG_DIR        = BASE_DIR / "logs"

# Common Voice Urdu specific
CV_DIR     = RAW_DIR / "cv-corpus-24.0-2025-12-05-ur" / "cv-corpus-24.0-2025-12-05" / "ur"
CLIPS_DIR  = CV_DIR / "clips"
TRAIN_TSV  = CV_DIR / "train.tsv"
DEV_TSV    = CV_DIR / "dev.tsv"
TEST_TSV   = CV_DIR / "test.tsv"
VOCAB_PATH     = PROCESSED_DIR / "vocab.json"
MODEL_PATH     = CHECKPOINT_DIR / "best_model.pt"

# ── Audio ──────────────────────────────────────────────
SAMPLE_RATE    = 16000
MAX_SECONDS    = 10
N_MELS         = 80
N_FFT          = 400
HOP_LENGTH     = 160

# ── Model ──────────────────────────────────────────────
RNN_HIDDEN     = 256
RNN_LAYERS     = 3
DROPOUT        = 0.2

# ── Training ───────────────────────────────────────────
BATCH_SIZE     = 32
EPOCHS         = 50
LEARNING_RATE  = 1e-3
TRAIN_SPLIT    = 0.9
RANDOM_SEED    = 42

# ── MLflow ─────────────────────────────────────────────
MLFLOW_EXP     = "urdu_asr_prod"

# Create dirs if they don't exist
for d in [PROCESSED_DIR, CHECKPOINT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)