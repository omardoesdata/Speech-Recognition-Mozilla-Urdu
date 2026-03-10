# src/dataset.py
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from src.config import CLIPS_DIR, TRAIN_TSV, DEV_TSV, BATCH_SIZE, RANDOM_SEED
from src.utils import extract_mel, encode_text, get_logger

logger = get_logger(__name__)


# ── Load Common Voice TSV ─────────────────────────────
def load_common_voice(tsv_path: Path, clips_dir: Path) -> pd.DataFrame:
    """
    Loads a Common Voice TSV file and returns a cleaned DataFrame.
    Columns: file_path, sentence
    """
    df = pd.read_csv(tsv_path, sep='\t')

    # Common Voice uses 'path' and 'sentence' columns
    df = df[['path', 'sentence']].dropna()
    df = df.rename(columns={'path': 'filename', 'sentence': 'text'})

    # Build full file path
    df['file_path'] = df['filename'].apply(
        lambda x: str(clips_dir / x)
    )

    # Drop files that don't exist
    df = df[df['file_path'].apply(lambda x: Path(x).exists())]
    df = df.reset_index(drop=True)

    logger.info(f"Loaded {len(df)} samples from {tsv_path.name}")
    return df


# ── PyTorch Dataset ───────────────────────────────────
class UrduASRDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, char2idx: dict):
        self.df       = dataframe.reset_index(drop=True)
        self.char2idx = char2idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row     = self.df.iloc[idx]
        feature = extract_mel(row['file_path'])
        label   = encode_text(str(row['text']), self.char2idx)

        if len(label) == 0:
            label = [0]

        return feature, torch.tensor(label, dtype=torch.long)


# ── Collate Function ──────────────────────────────────
def collate_fn(batch):
    """
    Pads features and labels to same length within a batch.
    """
    features, labels = zip(*batch)

    # Pad features along time dimension
    feat_lengths = [f.shape[1] for f in features]
    max_feat_len = max(feat_lengths)
    padded_feats = torch.zeros(len(features), features[0].shape[0], max_feat_len)
    for i, f in enumerate(features):
        padded_feats[i, :, :f.shape[1]] = f

    # Pad labels
    label_lengths = [len(l) for l in labels]
    max_label_len = max(label_lengths)
    padded_labels = torch.zeros(len(labels), max_label_len, dtype=torch.long)
    for i, l in enumerate(labels):
        padded_labels[i, :len(l)] = l

    return (
        padded_feats,
        padded_labels,
        torch.tensor(feat_lengths),
        torch.tensor(label_lengths)
    )


# ── DataLoaders ───────────────────────────────────────
def get_dataloaders(char2idx: dict) -> tuple:
    """
    Loads train and validation datasets and returns DataLoaders.
    """
    train_df = load_common_voice(TRAIN_TSV, CLIPS_DIR)
    val_df   = load_common_voice(DEV_TSV,   CLIPS_DIR)

    train_dataset = UrduASRDataset(train_df, char2idx)
    val_dataset   = UrduASRDataset(val_df,   char2idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    logger.info(f"Train batches : {len(train_loader)}")
    logger.info(f"Val batches   : {len(val_loader)}")

    return train_loader, val_loader