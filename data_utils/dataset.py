import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torchvision.transforms as transforms
from utils.config import Config

class LFWPairDataset(Dataset):
    """
    Dataset class for loading pairs of facial images.
    Loads grayscale images, applies transformations, and normalization.
    """

    def __init__(self, pairs_path: str = None, transform=None, is_train: bool = True):
        self.is_train = is_train
        
        # Load normalization stats
        try:
            stats = np.load(Config.NORMALIZATION_STATS_PATH, allow_pickle=True).item()
            self.mean = [stats['mean']] # Single channel
            self.std = [stats['std']]   # Single channel
        except Exception:
            print("Warning: Normalization stats not found. Using default [0.5, 0.5].")
            self.mean = [0.5]
            self.std = [0.5]

        # Define transforms
        if transform:
            self.transform = transform
        else:
            transforms_list = [
                transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std)
            ]
            
            # Add augmentation only for training
            if self.is_train and Config.USE_AUGMENTATION:
                # Augmentations that preserve identity
                transforms_list.insert(0, transforms.RandomRotation(Config.ROTATION_RANGE))
                transforms_list.insert(0, transforms.RandomHorizontalFlip(p=Config.HORIZONTAL_FLIP_PROB))
            
            self.transform = transforms.Compose(transforms_list)

        # Load pairs
        if pairs_path:
            self.pairs = np.load(pairs_path, allow_pickle=True)
        else:
            self.pairs = [] # Should be populated manually or via another method if no file

    def __getitem__(self, index):
        img1_path, img2_path, label = self.pairs[index]
        
        img1 = self._load_image(img1_path)
        img2 = self._load_image(img2_path)
        
        return img1, img2, torch.tensor(float(label), dtype=torch.float32)

    def __len__(self):
        return len(self.pairs)

    def _load_image(self, path):
        # Open and convert to grayscale (L)
        img = Image.open(path).convert('L')
        if self.transform:
            img = self.transform(img)
        return img

