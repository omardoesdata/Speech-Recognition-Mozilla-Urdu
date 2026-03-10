# src/audio_input.py
import os
import sys
import time
import tempfile
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
from src.utils import get_logger

sys.stdout.reconfigure(encoding='utf-8')

logger     = get_logger(__name__)
SAMPLE_RATE = 16000


def record_audio(duration: int = 5) -> str:
    print(f"\nRecording for {duration} seconds...")
    print("Speak now!")

    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)

    print("  RECORDING...")

    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype=np.int16
    )
    sd.wait()

    print("  Recording stopped!")

    tmp_path = tempfile.mktemp(suffix='.wav')
    wav.write(tmp_path, SAMPLE_RATE, audio)

    return tmp_path


def select_audio_mode() -> str:
    print("\n" + "=" * 50)
    print("       URDU ASR -- AUDIO INPUT")
    print("=" * 50)
    print("  1. Upload a file (MP3 / WAV)")
    print("  2. Live microphone recording")
    print("  3. Exit")
    print("=" * 50)

    while True:
        choice = input("\nSelect option (1/2/3): ").strip()

        if choice == "1":
            return handle_file_input()
        elif choice == "2":
            return handle_mic_input()
        elif choice == "3":
            print("Exiting...")
            sys.exit(0)
        else:
            print("Invalid choice. Please enter 1, 2 or 3.")


def handle_file_input() -> str:
    print("\nFILE INPUT")
    print("-" * 40)

    while True:
        path = input("Enter full path to MP3/WAV file: ").strip().strip('"')

        if not path:
            print("Path cannot be empty.")
            continue
        if not os.path.exists(path):
            print(f"File not found: {path}")
            continue
        if not path.lower().endswith(('.mp3', '.wav')):
            print("Only MP3 and WAV files are supported.")
            continue

        print(f"File selected: {path}")
        return path


def handle_mic_input() -> str:
    print("\nMICROPHONE RECORDING")
    print("-" * 40)

    while True:
        duration_input = input("Recording duration in seconds (default 5): ").strip()

        if duration_input == "":
            duration = 5
        elif duration_input.isdigit() and int(duration_input) > 0:
            duration = int(duration_input)
        else:
            print("Please enter a valid number of seconds.")
            continue
        break

    tmp_path = record_audio(duration=duration)
    print(f"Audio saved temporarily: {tmp_path}")
    return tmp_path