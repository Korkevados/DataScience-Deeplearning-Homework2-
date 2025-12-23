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
from data_utils.lfw_pairs_protocol import parse_lfw_pairs_file
from utils.visualize import visualize_pairs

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
        self._eps = 1e-12

    @staticmethod
    def _find_best_threshold(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
        """
        Finds a threshold in [0,1] that maximizes accuracy for the rule: pred = (prob > threshold).

        Returns:
            (best_threshold, best_accuracy)
        """
        if probs.size == 0:
            return 0.5, 0.0

        probs = probs.astype(np.float64, copy=False)
        labels = labels.astype(np.int64, copy=False)

        # Evaluate candidate thresholds at the unique probability values (plus a fixed 0.5 candidate).
        candidates = np.unique(probs)
        candidates = np.concatenate([candidates, np.array([0.5], dtype=candidates.dtype)])

        best_t = 0.5
        best_acc = -1.0
        for t in candidates:
            preds = (probs > t).astype(np.int64)
            acc = float((preds == labels).mean())
            if acc > best_acc:
                best_acc = acc
                best_t = float(t)

        return best_t, best_acc

    def _predict_probs_for_pairs(
        self,
        pairs: list[tuple[str, str, int]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Runs the model on a fixed list of pairs and returns:
          - probs: averaged probability for each pair (shape: [N])
          - labels: ground-truth labels for each pair (shape: [N])

        Evaluation is deterministic here: a single forward pass per pair, no test-time augmentation.
        """
        dataset = LFWPairDataset(pairs_path=None, is_train=False, use_augmentation=False)
        dataset.pairs = pairs

        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
        )

        n = len(dataset)
        sum_probs = np.zeros((n,), dtype=np.float64)
        labels_np: np.ndarray | None = None

        self.model.eval()
        with torch.no_grad():
            pos = 0
            rep_labels = []
            for img1, img2, labels in loader:
                img1 = img1.to(self.device)
                img2 = img2.to(self.device)

                outputs = self.model(img1, img2).squeeze()
                batch_probs = outputs.detach().cpu().numpy().astype(np.float64, copy=False)

                bs = batch_probs.shape[0]
                sum_probs[pos : pos + bs] += batch_probs
                pos += bs

                rep_labels.append(labels.detach().cpu().numpy())

            labels_np = np.concatenate(rep_labels, axis=0).astype(np.int64)

        probs = sum_probs.astype(np.float64)
        return probs, labels_np

    def evaluate(self, num_trials=500):
        """
        Performs pairwise verification evaluation on the test set.
        """
        if Config.PAIR_SOURCE == "lfw_protocol":
            print(f"Using LFW protocol test pairs: {Config.LFW_PAIRS_TEST_PATH}")
            test_pairs = parse_lfw_pairs_file(Config.LFW_PAIRS_TEST_PATH, Config.DATASET_PATH)
        else:
            # Generate test pairs on the fly
            test_pairs = self._generate_test_pairs(num_trials)

        # Predict probabilities: single clean forward pass per pair (no test-time augmentation).
        all_probs, all_labels = self._predict_probs_for_pairs(test_pairs)

        # Threshold tuning: fit on LFW protocol "train" pairs and apply to test pairs.
        threshold = 0.5
        if Config.PAIR_SOURCE == "lfw_protocol":
            try:
                dev_pairs = parse_lfw_pairs_file(Config.LFW_PAIRS_TRAIN_PATH, Config.DATASET_PATH)
                dev_probs, dev_labels = self._predict_probs_for_pairs(dev_pairs)
                threshold, dev_acc = self._find_best_threshold(dev_probs, dev_labels)
                print(f"Threshold tuned on LFW train pairs: best_threshold={threshold:.4f}, dev_acc={dev_acc:.4f}")
            except Exception as e:
                print(f"Warning: threshold tuning failed; falling back to 0.5. Reason: {e}")
                threshold = 0.5

        all_preds = (all_probs > threshold).astype(int)
        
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
        print(f"Threshold: {threshold:.4f}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC AUC:   {auc:.4f}")
        print("="*30)

        # Save confusion matrix image
        self._plot_confusion_matrix(all_labels, all_preds)

        # Save one correct and one incorrect prediction visualization (if available)
        # We pick the first index of each type for simplicity.
        correct_indices = np.where(all_preds == all_labels)[0]
        incorrect_indices = np.where(all_preds != all_labels)[0]

        def _save_example(idx: int, tag: str) -> None:
            if idx is None:
                return
            pair = test_pairs[int(idx)]
            ds = LFWPairDataset(pairs_path=None, is_train=False, use_augmentation=False)
            ds.pairs = [pair]
            loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
            with torch.no_grad():
                for img1, img2, labels in loader:
                    img1 = img1.to(self.device)
                    img2 = img2.to(self.device)
                    # Use precomputed probability for this pair
                    prob = float(all_probs[int(idx)])
                    visualize_pairs(img1[0], img2[0], float(labels[0].item()), prob, f"test_{tag}")
                    break

        _save_example(int(correct_indices[0]) if correct_indices.size > 0 else None, "correct")
        _save_example(int(incorrect_indices[0]) if incorrect_indices.size > 0 else None, "incorrect")

        return {
            "threshold": float(threshold),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": float(auc),
        }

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
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Diff', 'Same'],
            yticklabels=['Diff', 'Same']
        )
        plt.xlabel('Predicted')
        plt.ylabel('Ground Truth')
        plt.title('Confusion Matrix')
        os.makedirs(Config.RESULTS_RUN_DIR, exist_ok=True)
        save_path = os.path.join(Config.RESULTS_RUN_DIR, 'confusion_matrix.png')
        plt.savefig(save_path)
        plt.close()

