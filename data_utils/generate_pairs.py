import os
import random
import pathlib
import numpy as np
from tqdm import tqdm
from utils.config import Config

class PairGenerator:
    """
    Generates positive and negative pairs for training.
    """

    def __init__(self):
        self.dataset_path = pathlib.Path(Config.DATASET_PATH)
        self.train_list_path = Config.TRAIN_LIST_PATH
        self.output_path = 'data/train_pairs.npy'
        self.num_pairs = Config.NUM_PAIRS_PER_PERSON
        self.ratio = Config.POSITIVE_NEGATIVE_RATIO

    def load_train_people(self):
        """Loads list of people in the training set."""
        with open(self.train_list_path, 'r') as f:
            return [line.strip() for line in f if line.strip()]

    def get_person_images(self, person):
        """Returns list of image paths for a person."""
        person_dir = self.dataset_path / person
        return list(person_dir.glob('*.jpg')) + list(person_dir.glob('*.png'))

    def generate_pairs(self):
        """
        Generates positive and negative pairs.
        Format: [(img1_path, img2_path, label), ...]
        Label: 1 for same person, 0 for different
        """
        train_people = self.load_train_people()
        pairs = []
        
        print(f"Generating pairs for {len(train_people)} people...")
        
        # Pre-fetch all images to avoid repeated disk access
        person_to_images = {}
        all_images = []
        for person in tqdm(train_people, desc="Indexing images"):
            imgs = self.get_person_images(person)
            if imgs:
                person_to_images[person] = [str(p) for p in imgs]
                all_images.extend([str(p) for p in imgs])
        
        # Generate pairs
        for person in tqdm(train_people, desc="Generating pairs"):
            images = person_to_images.get(person, [])
            if len(images) < 2:
                continue # Need at least 2 images for positive pair
            
            # Generate positive pairs
            # We want roughly num_pairs positive pairs per person
            for _ in range(self.num_pairs):
                img1, img2 = random.sample(images, 2)
                pairs.append((img1, img2, 1))
                
                # Generate negative pair for each positive (to keep balance)
                # Pick a random other person
                other_person = person
                while other_person == person:
                    other_person = random.choice(train_people)
                
                other_imgs = person_to_images.get(other_person, [])
                if not other_imgs:
                    continue
                    
                img3 = random.choice(images)
                img4 = random.choice(other_imgs)
                pairs.append((img3, img4, 0))
        
        print(f"Generated {len(pairs)} pairs (Balanced: {len(pairs)//2} positive, {len(pairs)//2} negative)")
        
        # Shuffle pairs
        random.shuffle(pairs)
        
        # Save to file
        np.save(self.output_path, pairs)
        print(f"Saved pairs to {self.output_path}")

if __name__ == "__main__":
    generator = PairGenerator()
    generator.generate_pairs()



