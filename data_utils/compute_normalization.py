import os
import pathlib
import numpy as np
from PIL import Image
from tqdm import tqdm
from utils.config import Config

class NormalizationComputer:
    """
    Computes mean and standard deviation for the training dataset.
    Handles grayscale conversion as per requirement.
    """

    def __init__(self):
        self.dataset_path = pathlib.Path(Config.DATASET_PATH)
        self.train_list_path = Config.TRAIN_LIST_PATH
        self.output_path = Config.NORMALIZATION_STATS_PATH
        self.image_size = (Config.IMAGE_SIZE, Config.IMAGE_SIZE)

    def load_train_people(self):
        """Loads list of people in the training set."""
        if not os.path.exists(self.train_list_path):
            raise FileNotFoundError(f"Train list not found at {self.train_list_path}. Run data_preparation.py first.")
        
        with open(self.train_list_path, 'r') as f:
            return [line.strip() for line in f if line.strip()]

    def compute_stats(self):
        """
        Computes mean and std of all images in the training set.
        Images are converted to grayscale and resized.
        """
        train_people = self.load_train_people()
        print(f"Computing normalization stats for {len(train_people)} people...")
        
        pixel_sum = 0.0
        pixel_sq_sum = 0.0
        count = 0
        
        # Iterate through all training people and their images
        for person in tqdm(train_people, desc="Processing images"):
            person_dir = self.dataset_path / person
            if not person_dir.exists():
                continue
                
            for img_path in person_dir.glob('*.jpg'):
                try:
                    # Open, convert to grayscale (L), and resize
                    with Image.open(img_path) as img:
                        img = img.convert('L')
                        img = img.resize(self.image_size)
                        
                        # Convert to numpy array and normalize to [0, 1]
                        img_array = np.array(img) / 255.0
                        
                        # Accumulate sum and squared sum
                        pixel_sum += np.sum(img_array)
                        pixel_sq_sum += np.sum(img_array ** 2)
                        count += img_array.size
                        
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")

        if count == 0:
            raise ValueError("No images found in training set to compute statistics.")

        # Calculate mean and std
        mean = pixel_sum / count
        std = np.sqrt((pixel_sq_sum / count) - (mean ** 2))
        
        print(f"Computed Mean: {mean:.4f}")
        print(f"Computed Std: {std:.4f}")
        
        # Save to file
        stats = {'mean': mean, 'std': std}
        np.save(self.output_path, stats)
        print(f"Saved stats to {self.output_path}")
        
        return mean, std

if __name__ == "__main__":
    computer = NormalizationComputer()
    computer.compute_stats()



