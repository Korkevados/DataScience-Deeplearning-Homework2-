import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
from utils.config import Config

def visualize_pairs(img1, img2, label, prediction, index):
    """
    Visualizes a pair of images with their ground truth label and prediction.
    """
    img1 = img1.squeeze().cpu().numpy()
    img2 = img2.squeeze().cpu().numpy()
    
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img1, cmap='gray')
    axes[0].set_title("Image 1")
    axes[0].axis('off')
    
    axes[1].imshow(img2, cmap='gray')
    axes[1].set_title("Image 2")
    axes[1].axis('off')
    
    status = "Correct" if (prediction > 0.5) == (label > 0.5) else "Incorrect"
    label_text = "Same" if label > 0.5 else "Different"
    pred_text = "Same" if prediction > 0.5 else "Different"
    
    plt.suptitle(f"Ground Truth: {label_text} | Pred: {pred_text} ({prediction:.4f})\n{status}")
    
    # Save per-pair visualization into the current run directory
    os.makedirs(Config.RESULTS_RUN_DIR, exist_ok=True)
    filename = f"pair_{index}_{status.lower()}.png"
    save_path = os.path.join(Config.RESULTS_RUN_DIR, filename)
    plt.savefig(save_path)
    plt.close()


