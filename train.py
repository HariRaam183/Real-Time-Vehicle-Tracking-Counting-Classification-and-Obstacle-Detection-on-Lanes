"""
Training script for Vision Transformer Object Detector
"""

import os
import torch
import torch.optim as optim
from tqdm import tqdm
import argparse
from pathlib import Path

from model import VisionTransformerDetector, DetectionLoss
from dataset import get_voc_dataloaders


def train_epoch(model, train_loader, optimizer, loss_fn, device, epoch, num_epochs):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [TRAIN]')
    
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = tuple(t.to(device) for t in targets)
        
        # Forward
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, targets)
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(train_loader)
    print(f"[Epoch {epoch+1}] Train Loss: {avg_loss:.4f}")
    
    return avg_loss


def val_epoch(model, val_loader, loss_fn, device, epoch, num_epochs):
    """Validate for one epoch"""
    model.eval()
    total_loss = 0
    
    pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [VAL]')
    
    with torch.no_grad():
        for images, targets in pbar:
            images = images.to(device)
            targets = tuple(t.to(device) for t in targets)
            
            outputs = model(images)
            loss = loss_fn(outputs, targets)
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(val_loader)
    print(f"[Epoch {epoch+1}] Val Loss: {avg_loss:.4f}")
    
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description='Train Vision Transformer Object Detector')
    parser.add_argument('--voc-root', type=str, default='./Dataset/VOC2012_train_val',
                       help='Path to VOC dataset root')
    parser.add_argument('--num-epochs', type=int, default=15,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=5e-4,
                       help='Learning rate')
    parser.add_argument('--save-dir', type=str, default='./models',
                       help='Directory to save models')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[*] Using device: {device}")
    print(f"[*] Training Configuration:")
    print(f"    - Epochs: {args.num_epochs}")
    print(f"    - Batch Size: {args.batch_size}")
    print(f"    - Learning Rate: {args.learning_rate}")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Model
    print("[*] Creating improved model...")
    model = VisionTransformerDetector(
        num_classes=20,
        num_boxes=10,
        hidden_dim=512,  # Increased from 256
        model_name='google/vit-base-patch16-224'
    )
    model = model.to(device)
    print("[✓] Model created with improved architecture")
    print(f"    - Multi-layer feature fusion enabled")
    print(f"    - Classification loss weighted 2x higher")
    print(f"    - Stronger detection heads")
    
    # Dataset
    print(f"\n[*] Loading dataset from: {args.voc_root}")
    
    if not os.path.exists(args.voc_root):
        print(f"[!] Dataset not found at {args.voc_root}")
        return
    
    train_loader, val_loader = get_voc_dataloaders(
        args.voc_root,
        batch_size=args.batch_size,
        num_workers=0  # Set to 0 for Windows
    )
    
    print(f"[✓] Dataset loaded")
    print(f"    Train batches: {len(train_loader)}")
    print(f"    Val batches: {len(val_loader)}")
    
    # Optimizer and loss - IMPROVED settings for better convergence
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=args.learning_rate,
        weight_decay=1e-4  # Add weight decay for better regularization
    )
    # Warmup scheduler: linear warmup for 2 epochs, then cosine annealing
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.num_epochs,
        eta_min=1e-6
    )
    # Loss function with improved class weight balance
    loss_fn = DetectionLoss(
        num_classes=20,
        lambda_class=2.0,   # 2x weight on classification loss for better class accuracy
        lambda_coord=1.0,   # Standard weight on localization
        lambda_obj=1.0      # Standard weight on objectness
    )
    
    # Training
    print("\n" + "="*70)
    print("Starting Training")
    print("="*70 + "\n")
    
    best_val_loss = float('inf')
    
    for epoch in range(args.num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device, epoch, args.num_epochs)
        val_loss = val_epoch(model, val_loader, loss_fn, device, epoch, args.num_epochs)
        
        scheduler.step()
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, best_path)
            print(f"[✓] Best model saved: {best_path}\n")
        
        # Save periodic checkpoint
        if (epoch + 1) % 5 == 0:
            ckpt_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
            }, ckpt_path)
    
    # Save final model
    final_path = os.path.join(args.save_dir, 'final_model.pth')
    torch.save({'model_state_dict': model.state_dict()}, final_path)
    
    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Models saved to: {args.save_dir}/")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
