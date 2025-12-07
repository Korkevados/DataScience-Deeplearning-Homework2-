import os
import torch
import matplotlib.pyplot as plt
import numpy as np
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

    def log_metrics(self, mode, loss, accuracy, epoch):
        self.writer.add_scalar(f'{mode}/Loss', loss, epoch)
        self.writer.add_scalar(f'{mode}/Accuracy', accuracy, epoch)
        print(f"{mode.capitalize()} - Epoch {epoch}: Loss={loss:.4f}, Acc={accuracy:.4f}")

    def close(self):
        self.writer.close()

def save_checkpoint(model, optimizer, epoch, is_best=False):
    """Saves model checkpoint."""
    state = {
        'epoch': epoch,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    filepath = os.path.join(Config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pth')
    torch.save(state, filepath)
    
    if is_best:
        torch.save(state, Config.BEST_MODEL_PATH)
        print(f"Saved best model to {Config.BEST_MODEL_PATH}")

def plot_training_history(train_losses, val_losses, train_accs, val_accs):
    """Plots and saves training history."""
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Loss Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label='Training Loss')
    if val_losses:
        plt.plot(epochs, val_losses, 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'b-', label='Training Acc')
    if val_accs:
        plt.plot(epochs, val_accs, 'r-', label='Validation Acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    save_path = os.path.join(Config.RESULTS_DIR, 'training_history.png')
    plt.savefig(save_path)
    print(f"Saved training history plot to {save_path}")
    plt.close()

