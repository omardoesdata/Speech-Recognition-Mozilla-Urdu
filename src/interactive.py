# src/interactive.py
import os
import sys
from src.audio_input import select_audio_mode
from src.inference import UrduASR
from src.utils import get_logger

sys.stdout.reconfigure(encoding='utf-8')

logger = get_logger(__name__)


def run_interactive():
    print("\n" + "=" * 50)
    print("     URDU ASR -- INTERACTIVE MODE")
    print("=" * 50)

    print("\nLoading model...")
    asr = UrduASR()
    print("Model ready!\n")

    while True:
        wav_path = select_audio_mode()

        print("\nProcessing audio...")
        predicted = asr.predict(wav_path)

        print("\n" + "=" * 50)
        print("  Predicted Urdu Text:")
        print(f"  {predicted}")
        print("=" * 50)

        if wav_path.endswith('.wav') and 'tmp' in wav_path.lower():
            try:
                os.remove(wav_path)
            except:
                pass

        again = input("\nTest another audio? (y/n): ").strip().lower()
        if again != 'y':
            print("\nGoodbye!")
            break