# src/model.py
import torch
import torch.nn as nn
from src.config import N_MELS, RNN_HIDDEN, RNN_LAYERS, DROPOUT


class UrduASRModel(nn.Module):
    """
    Architecture:
    Input (Mel Spectrogram)
        → CNN blocks     (extract local spectral features)
        → BiGRU layers   (learn temporal patterns)
        → Linear layer   (output per character probability)
        → CTC Loss       (train without forced alignment)

    Input shape  : (batch, n_mels, time)
    Output shape : (time, batch, vocab_size)
    """

    def __init__(self, vocab_size: int,
                 n_mels: int     = N_MELS,
                 rnn_hidden: int = RNN_HIDDEN,
                 rnn_layers: int = RNN_LAYERS,
                 dropout: float  = DROPOUT):
        super().__init__()

        self.vocab_size = vocab_size

        # ── CNN Frontend ──────────────────────────────
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(dropout),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(dropout),
        )

        # After 2x MaxPool2d(2,2): freq = n_mels//4, channels = 64
        cnn_out_size = (n_mels // 4) * 64

        # ── BiGRU ─────────────────────────────────────
        self.rnn = nn.GRU(
            input_size=cnn_out_size,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if rnn_layers > 1 else 0.0
        )

        # ── Layer Norm ────────────────────────────────
        self.layer_norm = nn.LayerNorm(rnn_hidden * 2)

        # ── Classifier ────────────────────────────────
        self.fc = nn.Linear(rnn_hidden * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_mels, time)
        x = x.unsqueeze(1)              # (batch, 1, n_mels, time)
        x = self.cnn(x)                 # (batch, 64, n_mels//4, time//4)

        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2)      # (batch, time, channels, freq)
        x = x.reshape(b, t, c * f)     # (batch, time, features)

        x, _ = self.rnn(x)             # (batch, time, rnn_hidden*2)
        x = self.layer_norm(x)
        x = self.fc(x)                 # (batch, time, vocab_size)

        x = x.permute(1, 0, 2)        # (time, batch, vocab_size)
        return x


def build_model(vocab_size: int) -> UrduASRModel:
    model = UrduASRModel(vocab_size=vocab_size)
    total = sum(p.numel() for p in model.parameters())
    print(f"Model built -- {total:,} parameters")
    return model