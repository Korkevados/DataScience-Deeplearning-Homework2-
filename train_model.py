import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import numpy as np

from utils.config import Config
from utils.logging import Logger, save_checkpoint, plot_training_history
from utils.visualize import visualize_pairs
from models.siamese_network import SiameseNetwork
from models.losses import get_loss_function
from data_utils.dataset import LFWPairDataset
from training.evaluate import OneShotEvaluator

def main():
    # Setup Device
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    Config.print_config()
    logger = Logger()

    # Load Dataset
    print("\nLoading Datasets...")
    train_dataset = LFWPairDataset(pairs_path='data/train_pairs.npy', is_train=True)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY
    )
    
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
    best_acc = 0.0
    train_losses, train_accs = [], []
    evaluator = OneShotEvaluator(model, device)
    
    for epoch in range(1, Config.NUM_EPOCHS + 1):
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
        
        # Validation / Test Evaluation
        print("\nRunning Evaluation on Test Set...")
        test_acc = evaluator.evaluate()
        scheduler.step(epoch_loss) # Reduce LR based on training loss (or validation loss if available)
        
        # Checkpoint
        is_best = test_acc > best_acc
        if is_best:
            best_acc = test_acc
            
        save_checkpoint(model, optimizer, epoch, is_best)
        
        # Visualize some examples
        if epoch % 5 == 0:
            with torch.no_grad():
                # Take last batch from training to visualize
                visualize_pairs(img1[0], img2[0], labels[0].item(), outputs[0].item(), f"epoch_{epoch}")
    
    logger.close()
    plot_training_history(train_losses, [], train_accs, []) # Passing empty lists for validation if not strictly tracking separate val loss
    print("Training Complete.")

if __name__ == "__main__":
    main()

