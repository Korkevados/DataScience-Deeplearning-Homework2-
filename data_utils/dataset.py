import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torchvision.transforms as transforms
from utils.config import Config

class AddGaussianNoise:
    """
    Adds Gaussian noise to a tensor image with probability p.
    Expects input tensor in [0, 1]. Output is clamped to [0, 1].
    """

    def __init__(self, std: float, p: float):
        self.std = float(std)
        self.p = float(p)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.std <= 0.0 or self.p <= 0.0:
            return x
        if torch.rand(1).item() > self.p:
            return x
        return (x + torch.randn_like(x) * self.std).clamp(0.0, 1.0)

class LFWPairDataset(Dataset):
    """
    Dataset class for loading pairs of facial images.
    Loads grayscale images, applies transformations, and normalization.
    """

    def __init__(
        self,
        pairs_path: str = None,
        transform=None,
        is_train: bool = True,
        use_augmentation: bool | None = None,
        augmentation_repeats: int | None = None,
    ):
        self.is_train = is_train
        self.use_augmentation = use_augmentation
        self.augmentation_repeats = augmentation_repeats
        
        # Load normalization stats (optional)
        if Config.USE_DATA_STATS:
            try:
                stats = np.load(Config.NORMALIZATION_STATS_PATH, allow_pickle=True).item()
                self.mean = [float(stats.get("mean", 0.5))]  # single channel
                self.std = [float(stats.get("std", 0.5))]
            except Exception as e:
                print(f"Warning: could not load normalization stats from {Config.NORMALIZATION_STATS_PATH}: {e}")
                print("Falling back to default mean/std = 0.5")
                self.mean = [0.5]
                self.std = [0.5]
        else:
            # Explicitly disable data-dependent normalization
            self.mean = [0.5]
            self.std = [0.5]

        # Define transforms
        if transform:
            self.transform = transform
        else:
            enable_aug = self.use_augmentation if self.use_augmentation is not None else (self.is_train and Config.USE_AUGMENTATION)
            transforms_list = [transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)), transforms.ToTensor()]
            
            # Add augmentation only for training
            if enable_aug:
                # Augmentations that preserve identity
                transforms_list.insert(0, transforms.RandomRotation(Config.ROTATION_RANGE))
                transforms_list.insert(0, transforms.RandomHorizontalFlip(p=Config.HORIZONTAL_FLIP_PROB))
                # Noise works on tensors; keep it after ToTensor and before Normalize.
                transforms_list.append(AddGaussianNoise(Config.NOISE_STD, Config.NOISE_PROB))

            transforms_list.append(transforms.Normalize(mean=self.mean, std=self.std))
            
            self.transform = transforms.Compose(transforms_list)

        # Load pairs
        if pairs_path:
            self.pairs = np.load(pairs_path, allow_pickle=True)
        else:
            self.pairs = [] # Should be populated manually or via another method if no file

    def __getitem__(self, index):
        if len(self.pairs) == 0:
            raise IndexError("Dataset is empty: no pairs were provided.")

        base_index = index % len(self.pairs)
        img1_path, img2_path, label = self.pairs[base_index]
        
        img1 = self._load_image(img1_path)
        img2 = self._load_image(img2_path)
        
        return img1, img2, torch.tensor(float(label), dtype=torch.float32)

    def __len__(self):
        if not self.pairs:
            return 0

        enable_aug = self.use_augmentation if self.use_augmentation is not None else (self.is_train and Config.USE_AUGMENTATION)
        repeats_cfg = int(self.augmentation_repeats) if self.augmentation_repeats is not None else int(Config.TRAIN_AUGMENTATION_REPEATS)

        if self.is_train and enable_aug and repeats_cfg > 1:
            # Virtual expansion: each pair appears multiple times; stochastic transforms create new "images".
            return len(self.pairs) * repeats_cfg

        return len(self.pairs)

    def _load_image(self, path):
        # Open and convert to grayscale (L)
        img = Image.open(path).convert('L')
        if self.transform:
            img = self.transform(img)
        return img

