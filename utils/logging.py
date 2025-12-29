import os
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from utils.config import Config

class Logger:
    """
    Handles logging to TensorBoard and console.
    """
    def __init__(self):
        self.writer = SummaryWriter(log_dir=Config.LOG_DIR)
        os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(Config.RESULTS_DIR, exist_ok=True)
        os.makedirs(Config.RESULTS_RUN_DIR, exist_ok=True)

    def log_metrics(self, mode, loss, accuracy, epoch, dist_same=None, dist_diff=None):
        """
        Log metrics to TensorBoard and console.
        
        Args:
            mode: 'train' or 'val'
            loss: Loss value
            accuracy: Accuracy value
            epoch: Current epoch
            dist_same: Optional mean distance for same pairs (for contrastive loss)
            dist_diff: Optional mean distance for different pairs (for contrastive loss)
        """
        self.writer.add_scalar(f'{mode}/Loss', loss, epoch)
        self.writer.add_scalar(f'{mode}/Accuracy', accuracy, epoch)
        
        # Log distance statistics for contrastive loss
        if dist_same is not None and dist_diff is not None:
            self.writer.add_scalar(f'{mode}/Dist_Same', dist_same, epoch)
            self.writer.add_scalar(f'{mode}/Dist_Diff', dist_diff, epoch)
            
            # Sanity check: mean(D_same) should be < mean(D_diff) after a few epochs
            if dist_same >= dist_diff and epoch > 2:
                print(f"⚠ WARNING: {mode.capitalize()} - Epoch {epoch}: mean(D_same)={dist_same:.4f} >= mean(D_diff)={dist_diff:.4f}")
                print("   This may indicate the contrastive loss pipeline is not working correctly.")
            
            print(f"{mode.capitalize()} - Epoch {epoch}: Loss={loss:.4f}, Acc={accuracy:.4f}, D_same={dist_same:.4f}, D_diff={dist_diff:.4f}")
        else:
            print(f"{mode.capitalize()} - Epoch {epoch}: Loss={loss:.4f}, Acc={accuracy:.4f}")

    def close(self):
        self.writer.close()

def save_checkpoint(model, optimizer, epoch, is_best=False):
    """
    Save a checkpoint only when the model is currently the best on validation.

    This avoids storing per-epoch checkpoint files and keeps only the latest
    best-performing model at Config.BEST_MODEL_PATH.
    """
    if not is_best:
        return

    state = {
        'epoch': epoch,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    torch.save(state, Config.BEST_MODEL_PATH)
    print(f"Saved best model to {Config.BEST_MODEL_PATH}")

def plot_training_history(train_losses, val_losses, val_epochs, train_accs, val_accs):
    """Plots and saves training history.

    train_losses / train_accs are per-epoch.
    val_losses / val_accs are logged at epochs listed in val_epochs.
    """
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(12, 5))

    # Loss Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label='Training Loss')
    if val_losses and val_epochs:
        plt.plot(val_epochs, val_losses, 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Accuracy Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'b-', label='Training Acc')
    if val_accs and val_epochs:
        plt.plot(val_epochs, val_accs, 'r-', label='Validation Acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    save_path = os.path.join(Config.RESULTS_RUN_DIR, 'training_history.png')
    plt.savefig(save_path)
    print(f"Saved training history plot to {save_path}")
    plt.close()

def save_experiment_report(metrics):
    """
    Saves a text report with configuration and results.
    Only includes relevant parameters based on current settings.
    """
    timestamp = Config.RUN_ID
    report_filename = f"experiment_report_{timestamp}.txt"
    report_path = os.path.join(Config.RESULTS_RUN_DIR, report_filename)
    
    # Get only relevant parameters
    relevant_params = Config._get_relevant_params()
    
    with open(report_path, 'w') as f:
        f.write(f"Experiment Report - {timestamp}\n")
        f.write("="*40 + "\n\n")
        
        f.write("Configuration:\n")
        f.write("-" * 20 + "\n")
        for key, value in relevant_params.items():
            f.write(f"{key}: {value}\n")
        f.write("\n")
        
        f.write("Results:\n")
        f.write("-" * 20 + "\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")
            
    print(f"Saved experiment report to {report_path}")


