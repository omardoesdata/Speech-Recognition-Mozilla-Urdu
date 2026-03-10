# src/inference.py
import torch
import torch.nn.functional as F
from pathlib import Path
from src.utils import extract_mel, load_vocab, decode_text, load_checkpoint, get_logger
from src.model import build_model
from src.config import MODEL_PATH

logger = get_logger(__name__)


class UrduASR:
    """
    End-to-end Urdu ASR inference pipeline.

    Usage:
        asr = UrduASR()
        text = asr.predict("path/to/audio.wav")
        print(text)
    """

    def __init__(self, model_path: Path = MODEL_PATH):
        self.device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.char2idx, self.idx2char = load_vocab()
        self.model    = build_model(vocab_size=len(self.char2idx))
        load_checkpoint(self.model, model_path, self.device)
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"✅ UrduASR loaded — device: {self.device}")

    def predict(self, wav_path: str) -> str:
        """
        Full pipeline:
        WAV file → Mel Spectrogram → Model → Greedy Decode → Urdu Text
        """
        # Extract features
        feature = extract_mel(wav_path)                     # (n_mels, time)
        feature = feature.unsqueeze(0).to(self.device)      # (1, n_mels, time)

        # Run through model
        with torch.no_grad():
            output    = self.model(feature)                 # (time, 1, vocab_size)
            output    = output.squeeze(1)                   # (time, vocab_size)
            log_probs = F.log_softmax(output, dim=-1)

        # Greedy decode
        indices       = torch.argmax(log_probs, dim=-1).tolist()
        predicted     = decode_text(indices, self.idx2char)

        return predicted

    def predict_batch(self, wav_paths: list) -> list:
        """
        Predicts on a list of WAV files.
        Returns list of predicted strings.
        """
        return [self.predict(p) for p in wav_paths]