# src/utils.py
import torch
import torchaudio
import numpy as np
import json
import os
import logging
import tempfile
import soundfile as sf
from pathlib import Path
from src.config import (SAMPLE_RATE, N_MELS, N_FFT,
                        HOP_LENGTH, MAX_SECONDS, VOCAB_PATH)


def get_logger(name):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    return logging.getLogger(name)


def extract_mel(wav_path):
    from pydub import AudioSegment

    wav_path = str(wav_path)
    cleanup  = False

    # Convert MP3 to WAV if needed
    if wav_path.lower().endswith('.mp3'):
        audio    = AudioSegment.from_mp3(wav_path)
        audio    = audio.set_frame_rate(SAMPLE_RATE).set_channels(1)
        tmp      = tempfile.mktemp(suffix='.wav')
        audio.export(tmp, format='wav')
        wav_path = tmp
        cleanup  = True

    audio_data, sr = sf.read(wav_path)

    if cleanup:
        os.remove(wav_path)

    # Stereo to mono
    if len(audio_data.shape) > 1:
        audio_data = audio_data.mean(axis=1)

    # Trim to max duration
    max_samples = SAMPLE_RATE * MAX_SECONDS
    if len(audio_data) > max_samples:
        audio_data = audio_data[:max_samples]

    # Pad if too short
    if len(audio_data) < N_FFT:
        audio_data = np.pad(audio_data, (0, N_FFT - len(audio_data)))

    waveform = torch.tensor(audio_data, dtype=torch.float32).unsqueeze(0)

    # Resample if needed
    if sr != SAMPLE_RATE:
        waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(waveform)

    # Mel Spectrogram
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )(waveform)

    mel_db = torchaudio.transforms.AmplitudeToDB()(mel)
    return mel_db.squeeze(0)


def build_vocab(texts):
    all_chars = sorted(set("".join(texts)))
    vocab     = ["<blank>"] + all_chars
    char2idx  = {ch: i for i, ch in enumerate(vocab)}
    idx2char  = {i: ch for i, ch in enumerate(vocab)}
    return char2idx, idx2char


def save_vocab(char2idx):
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(char2idx, f, ensure_ascii=False, indent=2)


def load_vocab():
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        char2idx = json.load(f)
    idx2char = {int(i): ch for ch, i in char2idx.items()}
    return char2idx, idx2char


def encode_text(text, char2idx):
    return [char2idx[ch] for ch in text if ch in char2idx]


def decode_text(indices, idx2char, blank=0):
    result = []
    prev   = None
    for idx in indices:
        if idx != prev:
            if idx != blank:
                result.append(idx2char.get(idx, ""))
            prev = idx
    return "".join(result)


def save_checkpoint(model, path):
    torch.save(model.state_dict(), path)


def load_checkpoint(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()