import os
import argparse
import logging
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np

import config
from dataset import get_dataloaders, set_seed, ProceduralDataGenerator
from model import ResNet50UNet

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("training.log", mode="a")
    ]
)
logger = logging.getLogger(__name__)


class RunningConfusionMatrix:
    """Computes a stable running confusion matrix over the dataset to obtain mathematically correct global IoUs."""

    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.reset()

    def reset(self) -> None:
        self.matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds: np.ndarray, targets: np.ndarray) -> None:
        """Updates confusion matrix with predictions and ground truth.

        Args:
            preds (np.ndarray): Flattened array of predicted labels.
            targets (np.ndarray): Flattened array of ground truth labels.
        """
        preds_flat = preds.flatten()
        targets_flat = targets.flatten()

        # Filter out invalid mask values if any exist
        valid_mask = (targets_flat >= 0) & (targets_flat < self.num_classes)
        preds_flat = preds_flat[valid_mask]
        targets_flat = targets_flat[valid_mask]

        category = targets_flat * self.num_classes + preds_flat
        counts = np.bincount(category, minlength=self.num_classes ** 2)
        self.matrix += counts.reshape(self.num_classes, self.num_classes)

    def get_ious(self) -> np.ndarray:
        """Calculates Intersection-Over-Union for each class.

        IoU = TP / (TP + FP + FN)
        """
        tp = np.diag(self.matrix)
        fp = self.matrix.sum(axis=0) - tp
        fn = self.matrix.sum(axis=1) - tp
        union = tp + fp + fn

        ious = np.zeros(self.num_classes)
        valid_union = union > 0
        ious[valid_union] = tp[valid_union] / union[valid_union]
        ious[~valid_union] = np.nan
        return ious


def validate(model: nn.Module, val_loader: torch.utils.data.DataLoader, criterion: nn.Module, device: str):
    """Evaluates the model on validation dataset, calculating loss and mIoU."""
    model.eval()
    val_loss = 0.0
    conf_mat = RunningConfusionMatrix(config.NUM_CLASSES)

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)
            val_loss += loss.item() * images.size(0)

            # Extract predictions
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            targets = masks.cpu().numpy()
            conf_mat.update(preds, targets)

    avg_loss = val_loss / len(val_loader.dataset)
    ious = conf_mat.get_ious()
    valid_ious = ious[~np.isnan(ious)]
    miou = np.mean(valid_ious) if len(valid_ious) > 0 else 0.0

    return avg_loss, miou, ious


def train(args):
    # Set random seed
    set_seed(config.SEED)

    # 1. Auto-healing Dataset Verification
    if not os.path.exists(config.TRAIN_IMG_DIR) or len(os.listdir(config.TRAIN_IMG_DIR)) == 0:
        logger.info("Dataset directories not found or empty. Automatically generating procedural dataset splits...")
        ProceduralDataGenerator.generate_dataset_split(200, config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR)
        ProceduralDataGenerator.generate_dataset_split(50, config.VAL_IMG_DIR, config.VAL_MASK_DIR)
        ProceduralDataGenerator.generate_dataset_split(30, config.TEST_IMG_DIR, config.TEST_MASK_DIR)

    # 2. Setup DataLoaders
    train_loader, val_loader = get_dataloaders()
    logger.info(f"Loaded {len(train_loader.dataset)} training samples and {len(val_loader.dataset)} validation samples.")

    # 3. Model, Loss, Optimizer, and LR Scheduler
    model = ResNet50UNet(num_classes=config.NUM_CLASSES, pretrained=True)
    model.to(args.device)

    if args.freeze_backbone:
        model.freeze_backbone(True)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # Automatic Mixed Precision
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    best_miou = 0.0
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "best_unet_model.pth")

    logger.info("Starting training loop...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, masks in pbar:
            images = images.to(args.device)
            masks = masks.to(args.device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=args.use_amp):
                outputs = model(images)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Step Learning Rate Scheduler
        scheduler.step()

        # Compute average metrics
        avg_train_loss = train_loss / len(train_loader.dataset)
        avg_val_loss, val_miou, class_ious = validate(model, val_loader, criterion, args.device)

        # Log epoch summaries
        logger.info(
            f"Epoch {epoch}/{args.epochs} Summary | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val mIoU: {val_miou:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

        for idx, cls_name in enumerate(config.CLASSES):
            logger.info(f"  Class '{cls_name}' IoU: {class_ious[idx]:.4f}")

        # Checkpoint Best Model
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_miou": best_miou,
                "class_ious": class_ious,
            }, checkpoint_path)
            logger.info(f"--> Saved NEW BEST checkpoint with Validation mIoU: {best_miou:.4f}")

    logger.info(f"Training completed. Best validation mIoU achieved: {best_miou:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ResNet-50 U-Net Training Pipeline")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="Initial learning rate")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="Target device (cpu or cuda)")
    parser.add_argument("--use-amp", action="store_true", default=config.USE_AMP, help="Enable automatic mixed precision")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze ResNet-50 encoder weights")

    args = parser.parse_args()
    train(args)
