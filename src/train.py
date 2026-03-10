# src/train.py
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
from tqdm import tqdm
from src.config import (EPOCHS, LEARNING_RATE, CHECKPOINT_DIR,
                        MLFLOW_EXP, MODEL_PATH)
from src.utils import get_logger, save_checkpoint

logger = get_logger(__name__)


def train(model, train_loader, val_loader, device):
    """
    Full training loop with:
    - CTC Loss
    - Adam optimizer
    - ReduceLROnPlateau scheduler
    - MLflow experiment tracking
    - Best model checkpointing
    """

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=5,
        factor=0.5
    )

    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    best_val = float('inf')

    mlflow.set_experiment(MLFLOW_EXP)

    with mlflow.start_run():

        # Log hyperparameters
        mlflow.log_params({
            "epochs"        : EPOCHS,
            "learning_rate" : LEARNING_RATE,
            "batch_size"    : train_loader.batch_size,
            "optimizer"     : "Adam",
            "scheduler"     : "ReduceLROnPlateau",
        })

        for epoch in range(EPOCHS):

            # ── Training Phase ────────────────────────
            model.train()
            train_loss  = 0.0
            valid_steps = 0

            for feats, labels, feat_lens, label_lens in tqdm(
                train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"
            ):
                feats  = feats.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                outputs    = model(feats)
                log_probs  = torch.nn.functional.log_softmax(outputs, dim=2)

                # 2x MaxPool2d(2,2) → time divided by 4
                input_lens = (feat_lens // 4).clamp(min=1)

                # Skip invalid batches
                valid_mask = input_lens >= label_lens
                if valid_mask.sum() == 0:
                    continue

                loss = ctc_loss(
                    log_probs[:, valid_mask, :],
                    labels[valid_mask],
                    input_lens[valid_mask],
                    label_lens[valid_mask]
                )

                if torch.isnan(loss) or torch.isinf(loss):
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

                train_loss  += loss.item()
                valid_steps += 1

            if valid_steps == 0:
                logger.warning(f"Epoch {epoch+1} — no valid training steps!")
                continue

            train_loss /= valid_steps

            # ── Validation Phase ──────────────────────
            model.eval()
            val_loss     = 0.0
            valid_vsteps = 0

            with torch.no_grad():
                for feats, labels, feat_lens, label_lens in tqdm(
                    val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"
                ):
                    feats  = feats.to(device)
                    labels = labels.to(device)

                    outputs    = model(feats)
                    log_probs  = torch.nn.functional.log_softmax(outputs, dim=2)

                    # 2x MaxPool2d(2,2) → time divided by 4
                    input_lens = (feat_lens // 4).clamp(min=1)

                    valid_mask = input_lens >= label_lens
                    if valid_mask.sum() == 0:
                        continue

                    loss = ctc_loss(
                        log_probs[:, valid_mask, :],
                        labels[valid_mask],
                        input_lens[valid_mask],
                        label_lens[valid_mask]
                    )

                    if torch.isnan(loss) or torch.isinf(loss):
                        continue

                    val_loss     += loss.item()
                    valid_vsteps += 1

            if valid_vsteps == 0:
                logger.warning(f"Epoch {epoch+1} — no valid validation steps!")
                continue

            val_loss /= valid_vsteps
            scheduler.step(val_loss)

            current_lr = optimizer.param_groups[0]['lr']

            # ── Logging ───────────────────────────────
            logger.info(
                f"Epoch {epoch+1:03d} | "
                f"Train: {train_loss:.4f} | "
                f"Val: {val_loss:.4f} | "
                f"LR: {current_lr:.6f}"
            )

            mlflow.log_metrics({
                "train_loss" : train_loss,
                "val_loss"   : val_loss,
                "lr"         : current_lr
            }, step=epoch)

            # ── Save Best Model ───────────────────────
            if 0 < val_loss < best_val:
                best_val = val_loss
                save_checkpoint(model, MODEL_PATH)
                logger.info(f"💾 Best model saved (val_loss={best_val:.4f})")

        mlflow.pytorch.log_model(model, "model")
        logger.info(f"✅ Training complete — best val loss: {best_val:.4f}")