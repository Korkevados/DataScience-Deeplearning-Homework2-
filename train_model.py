import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import numpy as np

from utils.config import Config
from utils.logging import Logger, save_checkpoint, plot_training_history, save_experiment_report
from utils.visualize import visualize_pairs
from models.siamese_network import SiameseNetwork
from models.losses import get_loss_function
from data_utils.dataset import LFWPairDataset
from data_utils.lfw_pairs_protocol import parse_lfw_pairs_file
from training.evaluate import OneShotEvaluator

def main():
    # Setup Device
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    Config.print_config()
    logger = Logger()

    # Load Dataset
    print("\nLoading Datasets...")
    base_train_pairs = None
    if Config.PAIR_SOURCE == "lfw_protocol":
        print(f"Using LFW protocol training pairs: {Config.LFW_PAIRS_TRAIN_PATH}")
        base_train_pairs = parse_lfw_pairs_file(Config.LFW_PAIRS_TRAIN_PATH, Config.DATASET_PATH)
    else:
        train_dataset_full = LFWPairDataset(pairs_path='data/train_pairs.npy', is_train=True)
        base_train_pairs = list(train_dataset_full.pairs)
    
    # Initialize Model
    print("\nInitializing Model...")
    model = SiameseNetwork().to(device)
    
    # Loss and Optimizer
    criterion = get_loss_function()
    
    if Config.OPTIMIZER == 'adam':
        optimizer = optim.Adam(
            model.parameters(), 
            lr=Config.LEARNING_RATE, 
            weight_decay=Config.WEIGHT_DECAY
        )
    else:
        optimizer = optim.SGD(
            model.parameters(), 
            lr=Config.LEARNING_RATE, 
            momentum=Config.MOMENTUM,
            weight_decay=Config.WEIGHT_DECAY
        )
        
    # LR Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=Config.LR_FACTOR, 
        patience=Config.LR_PATIENCE
    )
    
    # Training Loop
    print("\nStarting Training...")
    best_val_acc = 0.0
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []
    evaluator = OneShotEvaluator(model, device)
    
    for epoch in range(1, Config.NUM_EPOCHS + 1):
        # Randomly split training pairs into train/val each epoch (as requested)
        n_pairs = len(base_train_pairs)
        val_frac = float(Config.TRAIN_VAL_SPLIT)
        val_count = int(round(n_pairs * val_frac))
        val_count = max(1, min(val_count, n_pairs - 1))  # keep both splits non-empty

        perm = np.random.permutation(n_pairs)
        val_idx = perm[:val_count]
        train_idx = perm[val_count:]

        epoch_train_pairs = [base_train_pairs[i] for i in train_idx]
        epoch_val_pairs = [base_train_pairs[i] for i in val_idx]

        train_dataset = LFWPairDataset(
            pairs_path=None,
            is_train=True,
            use_augmentation=True,
        )
        train_dataset.pairs = epoch_train_pairs

        val_dataset = LFWPairDataset(
            pairs_path=None,
            is_train=False,
            use_augmentation=False,
        )
        val_dataset.pairs = epoch_val_pairs

        train_loader = DataLoader(
            train_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=True,
            num_workers=Config.NUM_WORKERS,
            pin_memory=Config.PIN_MEMORY
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
            pin_memory=Config.PIN_MEMORY
        )

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{Config.NUM_EPOCHS}")
        
        for img1, img2, labels in loop:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            
            # Forward
            outputs = model(img1, img2).squeeze()
            loss = criterion(outputs, labels)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Metrics
            running_loss += loss.item()
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            loop.set_postfix(loss=loss.item())
            
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total
        
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc)
        
        logger.log_metrics("train", epoch_loss, epoch_acc, epoch)

        # Validation (no augmentation, split resampled each epoch)
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for img1, img2, labels in tqdm(val_loader, desc="Validating", leave=False):
                img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
                outputs = model(img1, img2).squeeze()
                loss = criterion(outputs, labels)
                val_running_loss += loss.item()
                preds = (outputs > 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_running_loss / max(len(val_loader), 1)
        val_acc = val_correct / max(val_total, 1)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        logger.log_metrics("val", val_loss, val_acc, epoch)

        # Scheduler based on validation loss (better proxy for generalization than train loss)
        scheduler.step(val_loss)

        # Checkpoint:
        # - Always save "best model" immediately when validation accuracy improves
        # - Save regular epoch checkpoints only every 5 epochs
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, is_best=True)
        elif epoch % 5 == 0:
            save_checkpoint(model, optimizer, epoch, is_best=False)
        
        # Visualize some examples
        if epoch % 5 == 0:
            with torch.no_grad():
                # Take last batch from training to visualize
                visualize_pairs(img1[0], img2[0], labels[0].item(), outputs[0].item(), f"epoch_{epoch}")
    
    logger.close()
    plot_training_history(train_losses, val_losses, train_accs, val_accs)

    # Final test evaluation ONCE (no augmentation / repeats are used anywhere in evaluation now)
    print("\nRunning FINAL evaluation on Test Set...")
    final_test_acc = evaluator.evaluate()
    
    # Save experiment report
    final_metrics = {
        "best_val_accuracy": best_val_acc,
        "final_test_accuracy": final_test_acc,
        "final_train_loss": train_losses[-1] if train_losses else 0.0,
        "final_train_accuracy": train_accs[-1] if train_accs else 0.0,
        "total_epochs_trained": len(train_losses)
    }
    save_experiment_report(final_metrics)
    
    print("Training Complete.")

if __name__ == "__main__":
    main()

