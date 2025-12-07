import torch
import numpy as np
import random
import pathlib
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
from utils.config import Config
from data_utils.dataset import LFWPairDataset

class OneShotEvaluator:
    """
    Evaluates the model using N-way One-Shot learning protocol or Pairwise verification.
    For LFW, standard is often Pairwise Verification (Same/Diff).
    But "One-Shot" implies N-way classification.
    
    Given the assignment context ("determine whether they are the same person"),
    we focus on the Verification Task (Same/Different) on the test set.
    """

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.batch_size = Config.BATCH_SIZE
        
        # We need to generate pairs for the test set dynamically or load them
        # For true one-shot eval, we typically take pairs from the test set people.
        self.dataset_path = Config.DATASET_PATH
        self.test_list_path = Config.TEST_LIST_PATH

    def evaluate(self, num_trials=500):
        """
        Performs pairwise verification evaluation on the test set.
        """
        self.model.eval()
        
        # Generate test pairs on the fly
        test_pairs = self._generate_test_pairs(num_trials)
        test_dataset = LFWPairDataset(pairs_path=None, is_train=False)
        test_dataset.pairs = test_pairs # Inject pairs manually
        
        test_loader = torch.utils.data.DataLoader(
            test_dataset, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=Config.NUM_WORKERS
        )
        
        all_labels = []
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for img1, img2, labels in tqdm(test_loader, desc="Evaluating"):
                img1 = img1.to(self.device)
                img2 = img2.to(self.device)
                
                # Output is probability of being SAME person (1.0)
                outputs = self.model(img1, img2).squeeze()
                
                all_probs.extend(outputs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)
        all_preds = (all_probs > 0.5).astype(int)
        
        # Calculate Metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except ValueError:
            auc = 0.5

        print("\n" + "="*30)
        print("TEST SET EVALUATION RESULTS")
        print("="*30)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC AUC:   {auc:.4f}")
        print("="*30)
        
        self._plot_confusion_matrix(all_labels, all_preds)
        
        return accuracy

    def _generate_test_pairs(self, num_trials):
        """Generates random pairs from test people."""
        with open(self.test_list_path, 'r') as f:
            test_people = [line.strip() for line in f if line.strip()]
            
        pairs = []
        person_to_images = {}
        
        dataset_path = pathlib.Path(self.dataset_path)
        
        for person in test_people:
            imgs = list((dataset_path / person).glob('*.jpg'))
            if imgs:
                person_to_images[person] = [str(p) for p in imgs]
                
        # Generate balanced pairs
        for _ in range(num_trials // 2):
            # Positive
            person = random.choice(test_people)
            imgs = person_to_images.get(person, [])
            if len(imgs) >= 2:
                img1, img2 = random.sample(imgs, 2)
                pairs.append((img1, img2, 1))
            
            # Negative
            p1, p2 = random.sample(test_people, 2)
            imgs1 = person_to_images.get(p1, [])
            imgs2 = person_to_images.get(p2, [])
            if imgs1 and imgs2:
                pairs.append((random.choice(imgs1), random.choice(imgs2), 0))
                
        return pairs

    def _plot_confusion_matrix(self, labels, preds):
        cm = confusion_matrix(labels, preds)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Diff', 'Same'], yticklabels=['Diff', 'Same'])
        plt.xlabel('Predicted')
        plt.ylabel('Ground Truth')
        plt.title('Confusion Matrix')
        plt.savefig(os.path.join(Config.RESULTS_DIR, 'confusion_matrix.png'))
        plt.close()

