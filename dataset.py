import os
import random
import logging
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import config

# Set up logging for this module
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def set_seed(seed: int = 42) -> None:
    """Sets random seed for reproducibility across random, numpy, and PyTorch.

    Args:
        seed (int): The seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed set to {seed}")


class ProceduralDataGenerator:
    """Procedurally generates a multi-class semantic segmentation dataset with 5 classes

    (Background, Box, Disk, Triangle, Line) to provide a rich, runnable segmentation dataset out-of-the-box.
    """

    @staticmethod
    def create_random_shape_scene(height: int = 256, width: int = 256):
        """Generates a random image and its corresponding segmentation mask with 5 classes.

        Args:
            height (int): Height of the generated image.
            width (int): Width of the generated image.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Generated RGB image and class index mask.
        """
        # Create a textured or slightly noisy background image (Class 0)
        img = np.random.randint(15, 45, (height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.uint8)  # Default Background (0)

        # Let's add some geometric shapes with random positions, sizes, and colors
        # Ensure classes are drawn sequentially so we have overlap and variety

        # Class 1: Box / Rectangle
        for _ in range(random.randint(1, 3)):
            x1, y1 = random.randint(10, width - 80), random.randint(10, height - 80)
            w, h = random.randint(30, 80), random.randint(30, 80)
            color = (random.randint(150, 255), random.randint(0, 50), random.randint(0, 50))
            cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), color, -1)
            cv2.rectangle(mask, (x1, y1), (x1 + w, y1 + h), 1, -1)

        # Class 2: Disk / Circle
        for _ in range(random.randint(1, 3)):
            r = random.randint(15, 40)
            cx, cy = random.randint(r + 10, width - r - 10), random.randint(r + 10, height - r - 10)
            color = (random.randint(0, 50), random.randint(150, 255), random.randint(0, 50))
            cv2.circle(img, (cx, cy), r, color, -1)
            cv2.circle(mask, (cx, cy), r, 2, -1)

        # Class 3: Triangle
        for _ in range(random.randint(1, 2)):
            pt1 = [random.randint(10, width - 10), random.randint(10, height - 10)]
            pt2 = [pt1[0] + random.randint(-40, 40), pt1[1] + random.randint(30, 70)]
            pt3 = [pt1[0] + random.randint(-60, 60), pt1[1] + random.randint(10, 50)]
            pts = np.array([pt1, pt2, pt3], np.int32)
            color = (random.randint(0, 50), random.randint(0, 50), random.randint(150, 255))
            cv2.fillPoly(img, [pts], color)
            cv2.fillPoly(mask, [pts], 3)

        # Class 4: Line
        for _ in range(random.randint(2, 4)):
            pt1 = (random.randint(10, width - 10), random.randint(10, height - 10))
            pt2 = (random.randint(10, width - 10), random.randint(10, height - 10))
            thickness = random.randint(4, 10)
            color = (random.randint(180, 255), random.randint(180, 255), random.randint(0, 50))
            cv2.line(img, pt1, pt2, color, thickness)
            cv2.line(mask, pt1, pt2, 4, thickness)

        # Add Gaussian noise to make it feel more organic and physically realistic
        noise = np.random.normal(0, 8, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return img, mask

    @classmethod
    def generate_dataset_split(cls, num_samples: int, img_dir: str, mask_dir: str) -> None:
        """Generates and saves images and masks to their respective folders.

        Args:
            num_samples (int): Number of image-mask pairs to create.
            img_dir (str): Destination directory for images.
            mask_dir (str): Destination directory for masks.
        """
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        logger.info(f"Generating {num_samples} samples into {img_dir} and {mask_dir}...")
        for i in range(num_samples):
            img, mask = cls.create_random_shape_scene(config.IMAGE_HEIGHT, config.IMAGE_WIDTH)
            img_path = os.path.join(img_dir, f"sample_{i:04d}.png")
            mask_path = os.path.join(mask_dir, f"sample_{i:04d}.png")

            cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(mask_path, mask)


class SemanticSegmentationDataset(Dataset):
    """Robust PyTorch Dataset for loading image-mask pairs with Albumentations augmentation.

    Gracefully handles missing or corrupted files with helpful logging.
    """

    def __init__(self, img_dir: str, mask_dir: str, transform=None) -> None:
        """Initializes the dataset.

        Args:
            img_dir (str): Path to images directory.
            mask_dir (str): Path to masks directory.
            transform: Albumentations transformation pipeline.
        """
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform

        if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
            logger.warning(f"Directory {img_dir} or {mask_dir} does not exist yet. Please generate data first.")
            self.filenames = []
        else:
            self.filenames = sorted([
                f for f in os.listdir(img_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ])
            logger.info(f"Loaded {len(self.filenames)} samples from {img_dir}")

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int):
        """Loads and processes the image and mask at the specified index.

        Args:
            idx (int): Dataset index.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Augmented image and segmentation mask.
        """
        filename = self.filenames[idx]
        img_path = os.path.join(self.img_dir, filename)
        mask_path = os.path.join(self.mask_dir, filename)

        try:
            # Load image and convert to RGB
            img = cv2.imread(img_path)
            if img is None:
                raise ValueError(f"Failed to load image file: {img_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Load mask
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Failed to load mask file: {mask_path}")

        except Exception as e:
            logger.error(f"Error loading index {idx} ({filename}): {e}. Substituting with dummy zero tensor.")
            # Fallback placeholder to maintain pipeline integrity
            img = np.zeros((config.IMAGE_HEIGHT, config.IMAGE_WIDTH, 3), dtype=np.uint8)
            mask = np.zeros((config.IMAGE_HEIGHT, config.IMAGE_WIDTH), dtype=np.uint8)

        # Apply spatial/pixel augmentations
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]

        # Ensure mask is a LongTensor for CrossEntropyLoss
        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.long)
        else:
            mask = mask.long()

        return img, mask


def get_augmentations():
    """Defines the training and validation augmentation pipelines using Albumentations."""
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30, p=0.5, border_mode=0),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    val_transform = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    return train_transform, val_transform


def get_dataloaders():
    """Generates the train and validation PyTorch DataLoader instances.

    Returns:
        Tuple[DataLoader, DataLoader]: Training and validation loaders.
    """
    train_transform, val_transform = get_augmentations()

    train_dataset = SemanticSegmentationDataset(
        img_dir=config.TRAIN_IMG_DIR,
        mask_dir=config.TRAIN_MASK_DIR,
        transform=train_transform
    )

    val_dataset = SemanticSegmentationDataset(
        img_dir=config.VAL_IMG_DIR,
        mask_dir=config.VAL_MASK_DIR,
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=False
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # If run directly, set seed and generate sample dataset
    set_seed(config.SEED)
    logger.info("Initializing procedural dataset generation...")
    ProceduralDataGenerator.generate_dataset_split(200, config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR)
    ProceduralDataGenerator.generate_dataset_split(50, config.VAL_IMG_DIR, config.VAL_MASK_DIR)
    ProceduralDataGenerator.generate_dataset_split(30, config.TEST_IMG_DIR, config.TEST_MASK_DIR)
    logger.info("Procedural dataset generation complete.")
