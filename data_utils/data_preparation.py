import os
import random
import pathlib
from typing import List, Tuple
from utils.config import Config

class DataPreparation:
    """
    Handles splitting the LFW dataset into training, validation, and testing sets.
    Ensures no overlap of people between sets (person-disjoint split).
    """

    def __init__(self):
        self.dataset_path = pathlib.Path(Config.DATASET_PATH)
        self.train_ratio = Config.TRAIN_RATIO
        self.val_ratio = Config.VAL_RATIO
        self.test_ratio = Config.TEST_RATIO
        
        # Ensure output directories exist
        os.makedirs(os.path.dirname(Config.TRAIN_LIST_PATH), exist_ok=True)

    def get_all_people(self) -> List[str]:
        """
        Returns a list of all person names (subdirectories) in the dataset.
        Only includes directories with at least one image.
        """
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path '{self.dataset_path}' not found.")

        people = []
        for person_dir in self.dataset_path.iterdir():
            if person_dir.is_dir():
                # Check if directory has images
                images = list(person_dir.glob('*.jpg')) + list(person_dir.glob('*.png'))
                if images:
                    people.append(person_dir.name)
        
        return sorted(people)

    def split_dataset(self):
        """
        Splits the people into train, validation, and test sets.
        Writes the lists of names to files.
        """
        people = self.get_all_people()
        random.shuffle(people)
        
        total_people = len(people)
        train_end = int(total_people * self.train_ratio)
        val_end = int(total_people * (self.train_ratio + self.val_ratio))
        
        train_people = people[:train_end]
        val_people = people[train_end:val_end]
        test_people = people[val_end:]
        
        print(f"Total people: {total_people}")
        print(f"Training set: {len(train_people)} people")
        print(f"Validation set: {len(val_people)} people")
        print(f"Test set: {len(test_people)} people")
        
        self._write_list(Config.TRAIN_LIST_PATH, train_people)
        self._write_list(Config.VAL_LIST_PATH, val_people)
        self._write_list(Config.TEST_LIST_PATH, test_people)
        
        return train_people, val_people, test_people

    def _write_list(self, file_path: str, people_list: List[str]):
        """
        Writes a list of person names to a file.
        """
        try:
            with open(file_path, 'w') as f:
                for person in people_list:
                    f.write(f"{person}\n")
            print(f"Saved list to {file_path}")
        except Exception as e:
            print(f"Error writing to {file_path}: {e}")

if __name__ == "__main__":
    prep = DataPreparation()
    prep.split_dataset()



