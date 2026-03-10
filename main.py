# main.py
import argparse
import torch
import pandas as pd
from pathlib import Path
from src.config import (TRAIN_TSV, DEV_TSV, CLIPS_DIR, VOCAB_PATH, MODEL_PATH)
from src.utils import get_logger, build_vocab, save_vocab, load_vocab
from src.dataset import load_common_voice, get_dataloaders
from src.model import build_model
from src.train import train
from src.inference import UrduASR
from src.interactive import run_interactive

logger = get_logger(__name__)


def run_prepare():
    logger.info("=== Phase 1: Preparing Vocabulary ===")
    train_df    = load_common_voice(TRAIN_TSV, CLIPS_DIR)
    val_df      = load_common_voice(DEV_TSV,   CLIPS_DIR)
    all_df      = pd.concat([train_df, val_df], ignore_index=True)
    texts       = all_df["text"].tolist()
    char2idx, _ = build_vocab(texts)
    save_vocab(char2idx)
    logger.info(f"✅ Vocab built — {len(char2idx)} characters")
    logger.info(f"   Saved to: {VOCAB_PATH}")


def run_train():
    logger.info("=== Phase 2: Training ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    char2idx, _              = load_vocab()
    train_loader, val_loader = get_dataloaders(char2idx)
    model                    = build_model(vocab_size=len(char2idx)).to(device)
    train(model, train_loader, val_loader, device)


def run_evaluate():
    logger.info("=== Phase 3: Evaluation ===")
    from src.config import TEST_TSV
    asr     = UrduASR()
    test_df = load_common_voice(TEST_TSV, CLIPS_DIR)
    samples = test_df.sample(min(20, len(test_df)), random_state=42)
    correct = 0
    total   = 0
    print("\n" + "=" * 70)
    print(f"{'FILE':<25} {'ACTUAL':<20} {'PREDICTED':<20} {'MATCH'}")
    print("=" * 70)
    for _, row in samples.iterrows():
        predicted = asr.predict(row["file_path"])
        actual    = str(row["text"])
        match     = predicted.strip() == actual.strip()
        if match:
            correct += 1
        total += 1
        m = "✅" if match else "❌"
        print(f"{Path(row['file_path']).stem:<25} {actual:<20} {predicted:<20} {m}")
    print("=" * 70)
    print(f"\n✅ Accuracy: {correct}/{total} ({correct/total*100:.1f}%)")


def run_predict(wav_path):
    logger.info("=== Inference ===")
    asr       = UrduASR()
    predicted = asr.predict(wav_path)
    print(f"\n🎙️  Predicted Urdu text : {predicted}")


def run_interactive_mode():
    run_interactive()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Urdu ASR Pipeline")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["prepare", "train", "evaluate", "predict", "interactive"],
        help="Which phase to run"
    )
    parser.add_argument(
        "--wav",
        type=str,
        default=None,
        help="Path to WAV file for predict mode"
    )

    args = parser.parse_args()

    if args.mode == "prepare":
        run_prepare()
    elif args.mode == "train":
        run_train()
    elif args.mode == "evaluate":
        run_evaluate()
    elif args.mode == "predict":
        if not args.wav:
            print("❌ Please provide --wav path for predict mode")
        else:
            run_predict(args.wav)
    elif args.mode == "interactive":
        run_interactive_mode()