"""
Deepfake Detection - Training Script
Complete training pipeline with validation and model checkpointing
"""

import torch
import torch.nn as nn
from torch.optim import Adam
import numpy as np
import sys
import os
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import pandas as pd

from model import create_model
from dataset import prepare_data_from_csv


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def calculate_accuracy(outputs, targets):
    """Calculate classification accuracy"""
    batch_size = targets.size(0)
    _, pred = outputs.topk(1, 1, True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1))
    n_correct_elems = correct.float().sum().item()
    return 100 * n_correct_elems / batch_size


def train_epoch(epoch, num_epochs, data_loader, model, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    losses = AverageMeter()
    accuracies = AverageMeter()
    
    for i, (inputs, targets) in enumerate(data_loader):
        # Move to device
        inputs = inputs.to(device)
        targets = targets.to(device).long()
        
        # Forward pass
        _, outputs = model(inputs)
        loss = criterion(outputs, targets)
        acc = calculate_accuracy(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update metrics
        losses.update(loss.item(), inputs.size(0))
        accuracies.update(acc, inputs.size(0))
        
        # Print progress
        sys.stdout.write(
            f"\r[Epoch {epoch}/{num_epochs}] "
            f"[Batch {i}/{len(data_loader)}] "
            f"[Loss: {losses.avg:.4f}, Acc: {accuracies.avg:.2f}%]"
        )
        sys.stdout.flush()
    
    print()  # New line after epoch
    return losses.avg, accuracies.avg


def validate(epoch, model, data_loader, criterion, device):
    """Validate the model"""
    print('Validating...')
    model.eval()
    losses = AverageMeter()
    accuracies = AverageMeter()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(data_loader):
            # Move to device
            inputs = inputs.to(device)
            targets = targets.to(device).long()
            
            # Forward pass
            _, outputs = model(inputs)
            loss = criterion(outputs, targets)
            acc = calculate_accuracy(outputs, targets)
            
            # Get predictions
            _, preds = torch.max(outputs, 1)
            
            # Store predictions and targets
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())
            
            # Update metrics
            losses.update(loss.item(), inputs.size(0))
            accuracies.update(acc, inputs.size(0))
            
            # Print progress
            sys.stdout.write(
                f"\r[Batch {i}/{len(data_loader)}] "
                f"[Loss: {losses.avg:.4f}, Acc: {accuracies.avg:.2f}%]"
            )
            sys.stdout.flush()
    
    print(f'\nValidation Accuracy: {accuracies.avg:.2f}%')
    
    return all_targets, all_preds, losses.avg, accuracies.avg


def plot_training_history(train_losses, train_accs, val_losses, val_accs, save_path='training_history.png'):
    """Plot training and validation metrics"""
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot losses
    ax1.plot(epochs, train_losses, 'g-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'b-', label='Validation Loss', linewidth=2)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epochs', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracies
    ax2.plot(epochs, train_accs, 'g-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, val_accs, 'b-', label='Validation Accuracy', linewidth=2)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epochs', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history saved to {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Fake', 'Real'],
                yticklabels=['Fake', 'Real'],
                annot_kws={"size": 16})
    
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('Actual Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    
    # Calculate metrics
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Add metrics text
    metrics_text = f'Accuracy: {accuracy*100:.2f}%\n'
    metrics_text += f'Precision: {precision*100:.2f}%\n'
    metrics_text += f'Recall: {recall*100:.2f}%\n'
    metrics_text += f'F1-Score: {f1*100:.2f}%'
    
    plt.text(2.5, 1, metrics_text, fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}")
    plt.close()
    
    # Print detailed metrics
    print("\n" + "=" * 50)
    print("CONFUSION MATRIX METRICS")
    print("=" * 50)
    print(f"True Positives (Real correctly identified): {tp}")
    print(f"True Negatives (Fake correctly identified): {tn}")
    print(f"False Positives (Fake incorrectly as Real): {fp}")
    print(f"False Negatives (Real incorrectly as Fake): {fn}")
    print(f"\nAccuracy: {accuracy*100:.2f}%")
    print(f"Precision: {precision*100:.2f}%")
    print(f"Recall: {recall*100:.2f}%")
    print(f"F1-Score: {f1*100:.2f}%")
    print("=" * 50)


def train_model(csv_path, video_dir, output_dir='outputs', 
                num_epochs=20, batch_size=4, learning_rate=1e-5,
                sequence_length=20, train_split=0.8):
    """
    Complete training pipeline
    
    Args:
        csv_path: Path to CSV file with video names and labels
        video_dir: Directory containing processed videos
        output_dir: Directory to save outputs
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        sequence_length: Number of frames per video
        train_split: Fraction of data for training
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Prepare data
    print("\n" + "=" * 50)
    print("PREPARING DATA")
    print("=" * 50)
    train_loader, valid_loader, dataset_info = prepare_data_from_csv(
        csv_path=csv_path,
        video_dir=video_dir,
        train_split=train_split,
        sequence_length=sequence_length,
        batch_size=batch_size
    )
    
    # Create model
    print("\n" + "=" * 50)
    print("CREATING MODEL")
    print("=" * 50)
    model = create_model(num_classes=2)
    model = model.to(device)
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    
    # Training history
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    
    best_val_acc = 0.0
    
    # Training loop
    print("\n" + "=" * 50)
    print("STARTING TRAINING")
    print("=" * 50)
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Sequence length: {sequence_length}")
    print("=" * 50 + "\n")
    
    for epoch in range(1, num_epochs + 1):
        # Train
        train_loss, train_acc = train_epoch(
            epoch, num_epochs, train_loader, model, criterion, optimizer, device
        )
        
        # Validate
        val_targets, val_preds, val_loss, val_acc = validate(
            epoch, model, valid_loader, criterion, device
        )
        
        # Save history
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Save checkpoint
        checkpoint_path = os.path.join(output_dir, 'checkpoint_latest.pt')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc,
        }, checkpoint_path)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(output_dir, 'best_model.pt')
            torch.save(model.state_dict(), best_model_path)
            print(f"✓ New best model saved with validation accuracy: {val_acc:.2f}%")
        
        print(f"Epoch {epoch} Summary - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print("-" * 50 + "\n")
    
    # Plot training history
    print("\n" + "=" * 50)
    print("GENERATING PLOTS")
    print("=" * 50)
    plot_training_history(
        train_losses, train_accs, val_losses, val_accs,
        save_path=os.path.join(output_dir, 'training_history.png')
    )
    
    # Final confusion matrix
    plot_confusion_matrix(
        val_targets, val_preds,
        save_path=os.path.join(output_dir, 'confusion_matrix.png')
    )
    
    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    # Example usage
    train_model(
        csv_path='/path/to/labels.csv',
        video_dir='/path/to/processed_videos',
        output_dir='outputs',
        num_epochs=20,
        batch_size=4,
        learning_rate=1e-5,
        sequence_length=20,
        train_split=0.8
    )
