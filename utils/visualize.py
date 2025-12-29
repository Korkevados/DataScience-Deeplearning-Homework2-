import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
from utils.config import Config

def visualize_pairs(img1, img2, label, prediction_score, index, person1=None, img_num1=None, person2=None, img_num2=None, actual_prediction=None):
    """
    Visualizes a pair of images with their ground truth label and prediction.
    
    Args:
        img1, img2: Image tensors
        label: Ground truth label (1=same, 0=different)
        prediction_score: Model prediction score (for display)
        index: Identifier for filename
        person1, person2: Person names (optional)
        img_num1, img_num2: Image numbers (optional)
        actual_prediction: Actual model prediction (0 or 1) - if None, uses prediction_score > 0.5
    """
    img1 = img1.squeeze().cpu().numpy()
    img2 = img2.squeeze().cpu().numpy()
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img1, cmap='gray')
    # Add person name and image number below image 1
    title1 = "Image 1"
    if person1 and img_num1:
        title1 += f"\n{person1} (#{img_num1})"
    axes[0].set_title(title1, fontsize=10)
    axes[0].axis('off')
    
    axes[1].imshow(img2, cmap='gray')
    # Add person name and image number below image 2
    title2 = "Image 2"
    if person2 and img_num2:
        title2 += f"\n{person2} (#{img_num2})"
    axes[1].set_title(title2, fontsize=10)
    axes[1].axis('off')
    
    # Use actual_prediction if provided, otherwise use prediction_score > 0.5
    if actual_prediction is not None:
        pred_binary = int(actual_prediction)
    else:
        pred_binary = 1 if prediction_score > 0.5 else 0
    
    # Determine if prediction matches label
    label_binary = 1 if label > 0.5 else 0
    is_correct = (pred_binary == label_binary)
    status = "Correct" if is_correct else "Incorrect"
    label_text = "Same" if label_binary == 1 else "Different"
    pred_text = "Same" if pred_binary == 1 else "Different"
    
    # Add error type information if incorrect
    error_info = ""
    if not is_correct:
        if label_binary == 1 and pred_binary == 0:
            error_info = " (False Negative: Same person predicted as different)"
        elif label_binary == 0 and pred_binary == 1:
            error_info = " (False Positive: Different people predicted as same)"
    
    plt.suptitle(f"Ground Truth: {label_text} | Pred: {pred_text} ({prediction_score:.4f})\n{status}{error_info}", fontsize=11)
    
    # Save per-pair visualization into the current run directory
    os.makedirs(Config.RESULTS_RUN_DIR, exist_ok=True)
    # Use the index as-is (it already contains the full tag from evaluate.py)
    filename = f"pair_{index}.png"
    save_path = os.path.join(Config.RESULTS_RUN_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


