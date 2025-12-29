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
    def _find_best_threshold(scores: np.ndarray, labels: np.ndarray, is_distance: bool = False) -> tuple[float, float]:
        """
        Finds a threshold that maximizes accuracy.
        
        For probabilities (BCE): pred = (score > threshold)
        For distances (contrastive): pred = (distance < threshold)
        
        Args:
            scores: Probability scores OR -distance scores (when is_distance=True)
            labels: Ground truth labels
            is_distance: If True, scores are -distance (need to convert back to distances)
        
        Returns:
            (best_threshold, best_accuracy) - threshold is in distance space (positive) when is_distance=True
        """
        if scores.size == 0:
            return 0.5, 0.0

        scores = scores.astype(np.float64, copy=False)
        labels = labels.astype(np.int64, copy=False)

        if is_distance:
            # Convert -distance scores back to distances
            distances = -scores
            # Evaluate candidate thresholds at the unique distance values
            candidates = np.unique(distances)
            # Add default threshold (e.g., margin/2)
            default_threshold = Config.CONTRASTIVE_MARGIN / 2
            candidates = np.concatenate([candidates, np.array([default_threshold], dtype=candidates.dtype)])
            # Sort to ensure deterministic behavior
            candidates = np.sort(candidates)
            best_t = default_threshold
        else:
            # For probabilities: evaluate at unique score values
            candidates = np.unique(scores)
            # Add 0.5 as default
            candidates = np.concatenate([candidates, np.array([0.5], dtype=candidates.dtype)])
            # Sort to ensure deterministic behavior
            candidates = np.sort(candidates)
            best_t = 0.5
        
        best_acc = -1.0
        for t in candidates:
            if is_distance:
                # For distances: smaller distance = same person (label=1)
                preds = (distances < t).astype(np.int64)
            else:
                # For probabilities: higher probability = same person (label=1)
                preds = (scores > t).astype(np.int64)
            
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
          - scores: probability scores (BCE) or distance scores (contrastive) for each pair (shape: [N])
          - labels: ground-truth labels for each pair (shape: [N])

        For contrastive loss: returns -distance as score (smaller distance = higher score)
        For BCE loss: returns probability scores
        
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
        sum_scores = np.zeros((n,), dtype=np.float64)
        labels_np: np.ndarray | None = None

        self.model.eval()
        with torch.no_grad():
            pos = 0
            rep_labels = []
            for img1, img2, labels in loader:
                img1 = img1.to(self.device)
                img2 = img2.to(self.device)

                # Forward - depends on loss type
                if Config.LOSS_TYPE == 'contrastive':
                    # Get embeddings and compute distance
                    emb1 = self.model.forward_one(img1)
                    emb2 = self.model.forward_one(img2)
                    distance = torch.norm(emb1 - emb2, p=2, dim=1)
                    # For contrastive: use -distance as score (smaller distance = higher score)
                    # This allows ROC AUC to work correctly (higher score = more similar)
                    batch_scores = (-distance).detach().cpu().numpy().astype(np.float64, copy=False)
                else:
                    # BCE loss: use probability output
                    outputs = self.model(img1, img2).squeeze()
                    batch_scores = outputs.detach().cpu().numpy().astype(np.float64, copy=False)

                bs = batch_scores.shape[0]
                sum_scores[pos : pos + bs] += batch_scores
                pos += bs

                rep_labels.append(labels.detach().cpu().numpy())

            labels_np = np.concatenate(rep_labels, axis=0).astype(np.int64)

        scores = sum_scores.astype(np.float64)
        return scores, labels_np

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

        # Predict scores: single clean forward pass per pair (no test-time augmentation).
        # For contrastive: scores are -distance (smaller distance = higher score)
        # For BCE: scores are probabilities
        all_scores, all_labels = self._predict_probs_for_pairs(test_pairs)
        is_distance_based = (Config.LOSS_TYPE == 'contrastive')

        # Threshold tuning: fit on LFW protocol "train" pairs and apply to test pairs.
        if is_distance_based:
            # For contrastive: default threshold is margin/2
            threshold = Config.CONTRASTIVE_MARGIN / 2
        else:
            threshold = 0.5
            
        if Config.PAIR_SOURCE == "lfw_protocol":
            try:
                dev_pairs = parse_lfw_pairs_file(Config.LFW_PAIRS_TRAIN_PATH, Config.DATASET_PATH)
                dev_scores, dev_labels = self._predict_probs_for_pairs(dev_pairs)
                threshold, dev_acc = self._find_best_threshold(dev_scores, dev_labels, is_distance=is_distance_based)
                print(f"Threshold tuned on LFW train pairs: best_threshold={threshold:.4f}, dev_acc={dev_acc:.4f}")
            except Exception as e:
                print(f"Warning: threshold tuning failed; falling back to default. Reason: {e}")
                if is_distance_based:
                    threshold = Config.CONTRASTIVE_MARGIN / 2
                else:
                    threshold = 0.5

        # Predictions: for distances use < threshold, for probabilities use > threshold
        if is_distance_based:
            # For contrastive: all_scores are -distance, so we need to convert back to distance
            # Or we can use: if -distance > -threshold, then distance < threshold
            # Since all_scores = -distance, we check: all_scores > -threshold
            # But it's cleaner to work with distances directly
            all_distances = -all_scores  # Convert back to distances
            all_preds = (all_distances < threshold).astype(int)
        else:
            all_preds = (all_scores > threshold).astype(int)
        
        # Calculate Metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        try:
            # ROC AUC: use scores directly (for contrastive, scores = -distance, higher = more similar)
            auc = roc_auc_score(all_labels, all_scores)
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

        # Categorize predictions for detailed error analysis
        # False Positive: label=0 (different people), pred=1 (predicted same) - אנשים שונים שזוהו כאותו אדם
        false_positives = np.where((all_labels == 0) & (all_preds == 1))[0]
        # False Negative: label=1 (same person), pred=0 (predicted different) - אותו אדם שזוהה כשונים
        false_negatives = np.where((all_labels == 1) & (all_preds == 0))[0]
        # True Positives: label=1, pred=1 (correct same person)
        true_positives = np.where((all_labels == 1) & (all_preds == 1))[0]
        # True Negatives: label=0, pred=0 (correct different people)
        true_negatives = np.where((all_labels == 0) & (all_preds == 0))[0]

        def _extract_person_info(img_path: str) -> tuple[str, str]:
            """Extract person name and image number from path.
            Expected format: <dataset_root>/<person>/<person>_<index:04d>.jpg
            Returns: (person_name, image_number)
            """
            import pathlib
            path = pathlib.Path(img_path)
            person_name = path.parent.name
            # Extract image number from filename (e.g., "Person_0001.jpg" -> "0001")
            filename = path.stem  # Gets filename without extension
            if '_' in filename:
                # Format: person_name_index
                parts = filename.rsplit('_', 1)
                if len(parts) == 2:
                    return person_name, parts[1]
            return person_name, "?"

        def _save_example(idx: int, tag: str, error_type: str = "") -> None:
            if idx is None:
                return
            pair = test_pairs[int(idx)]
            img1_path, img2_path, label = pair
            
            # Extract person information
            person1, img_num1 = _extract_person_info(img1_path)
            person2, img_num2 = _extract_person_info(img2_path)
            
            ds = LFWPairDataset(pairs_path=None, is_train=False, use_augmentation=False)
            ds.pairs = [pair]
            loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
            with torch.no_grad():
                for img1, img2, labels in loader:
                    img1 = img1.to(self.device)
                    img2 = img2.to(self.device)
                    # Use precomputed score and prediction for this pair
                    score = float(all_scores[int(idx)])
                    pred = int(all_preds[int(idx)])  # Actual prediction (0 or 1)
                    # For visualization, convert distance-based score to probability-like value
                    if is_distance_based:
                        # Convert -distance back to a probability-like value for visualization
                        distance = -score
                        prob_viz = np.exp(-distance)  # Simple conversion for visualization
                    else:
                        prob_viz = score
                    # Include error type in filename for better organization
                    full_tag = f"test_{tag}_{error_type}" if error_type else f"test_{tag}"
                    # Pass the actual prediction (0 or 1) to visualize_pairs, not the score
                    visualize_pairs(img1[0], img2[0], float(labels[0].item()), prob_viz, full_tag, 
                                   person1, img_num1, person2, img_num2, actual_prediction=pred)
                    break

        # Save 3 examples of each error type
        num_examples = 3
        for i in range(min(num_examples, len(false_positives))):
            _save_example(int(false_positives[i]), f"incorrect_{i+1}", "false_positive")
        
        for i in range(min(num_examples, len(false_negatives))):
            _save_example(int(false_negatives[i]), f"incorrect_{i+1}", "false_negative")
        
        # Also save some correct examples for comparison
        if true_positives.size > 0:
            _save_example(int(true_positives[0]), "correct", "true_positive")
        if true_negatives.size > 0:
            _save_example(int(true_negatives[0]), "correct", "true_negative")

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

