import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import argparse
import time
from tqdm import tqdm
import numpy as np
from typing import Dict, Any
import json

from trpsteg_model import create_trpsteg_model, TRPStegLoss
from dataset import create_data_loaders, ImageQualityMetrics
from recursive_permutation import RecursivePermutation


class TRPStegTrainer:
    """
    Trainer class for TRPSteg model following paper specifications.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self.model = create_trpsteg_model(config).to(self.device)
        
        # Initialize loss function with beta parameter from paper
        self.criterion = TRPStegLoss(beta=config['beta'])
        
        # Initialize optimizer with paper parameters
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, 
            step_size=config.get('lr_step_size', 50), 
            gamma=config.get('lr_gamma', 0.5)
        )
        
        # Initialize data loaders
        self.train_loader, self.val_loader, self.test_loader = create_data_loaders(
            data_dir=config['data_dir'],
            batch_size=config['batch_size'],
            img_size=config['img_size'],
            num_secret_images=config.get('num_secret_images', 1),
            num_workers=config.get('num_workers', 4),
            use_synthetic=config.get('use_synthetic', False)
        )
        
        # Initialize metrics
        self.metrics = ImageQualityMetrics()
        
        # Initialize tensorboard writer
        self.writer = SummaryWriter(log_dir=config['log_dir'])
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
        print(f"Initialized TRPSteg Trainer")
        print(f"Model: {config['model_type']}")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        total_hiding_loss = 0.0
        total_extraction_loss = 0.0
        total_psnr_cover = 0.0
        total_psnr_secret = 0.0
        total_ssim_cover = 0.0
        total_ssim_secret = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch + 1}/{self.config["epochs"]}')
        
        for batch_idx, (cover_images, secret_images) in enumerate(pbar):
            cover_images = cover_images.to(self.device)
            
            # Handle different secret image formats
            if isinstance(secret_images, list):
                secret_images = [s.to(self.device) for s in secret_images]
            else:
                secret_images = secret_images.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            container_images, extracted_secrets = self.model(cover_images, secret_images)
            
            # Calculate loss
            loss, loss_dict = self.criterion(cover_images, container_images, secret_images, extracted_secrets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                # PSNR and SSIM for cover vs container
                psnr_cover = self.metrics.psnr(cover_images, container_images).item()
                ssim_cover = self.metrics.ssim(cover_images, container_images).item()
                
                # PSNR and SSIM for secret vs extracted
                if isinstance(secret_images, list):
                    psnr_secret = sum(self.metrics.psnr(s, e).item() 
                                    for s, e in zip(secret_images, extracted_secrets)) / len(secret_images)
                    ssim_secret = sum(self.metrics.ssim(s, e).item() 
                                    for s, e in zip(secret_images, extracted_secrets)) / len(secret_images)
                else:
                    psnr_secret = self.metrics.psnr(secret_images, extracted_secrets).item()
                    ssim_secret = self.metrics.ssim(secret_images, extracted_secrets).item()
            
            # Accumulate metrics
            total_loss += loss.item()
            total_hiding_loss += loss_dict['hiding_loss'].item()
            total_extraction_loss += loss_dict['extraction_loss'].item()
            total_psnr_cover += psnr_cover
            total_psnr_secret += psnr_secret
            total_ssim_cover += ssim_cover
            total_ssim_secret += ssim_secret
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.6f}',
                'PSNR_C': f'{psnr_cover:.2f}',
                'PSNR_S': f'{psnr_secret:.2f}',
                'LR': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })
            
            # Log to tensorboard every 100 batches
            if batch_idx % 100 == 0:
                global_step = self.current_epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('Train/Loss_Batch', loss.item(), global_step)
                self.writer.add_scalar('Train/PSNR_Cover_Batch', psnr_cover, global_step)
                self.writer.add_scalar('Train/PSNR_Secret_Batch', psnr_secret, global_step)
        
        # Calculate average metrics
        avg_metrics = {
            'loss': total_loss / num_batches,
            'hiding_loss': total_hiding_loss / num_batches,
            'extraction_loss': total_extraction_loss / num_batches,
            'psnr_cover': total_psnr_cover / num_batches,
            'psnr_secret': total_psnr_secret / num_batches,
            'ssim_cover': total_ssim_cover / num_batches,
            'ssim_secret': total_ssim_secret / num_batches
        }
        
        return avg_metrics
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0.0
        total_hiding_loss = 0.0
        total_extraction_loss = 0.0
        total_psnr_cover = 0.0
        total_psnr_secret = 0.0
        total_ssim_cover = 0.0
        total_ssim_secret = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for cover_images, secret_images in tqdm(self.val_loader, desc='Validation'):
                cover_images = cover_images.to(self.device)
                
                if isinstance(secret_images, list):
                    secret_images = [s.to(self.device) for s in secret_images]
                else:
                    secret_images = secret_images.to(self.device)
                
                # Forward pass
                container_images, extracted_secrets = self.model(cover_images, secret_images)
                
                # Calculate loss
                loss, loss_dict = self.criterion(cover_images, container_images, secret_images, extracted_secrets)
                
                # Calculate metrics
                psnr_cover = self.metrics.psnr(cover_images, container_images).item()
                ssim_cover = self.metrics.ssim(cover_images, container_images).item()
                
                if isinstance(secret_images, list):
                    psnr_secret = sum(self.metrics.psnr(s, e).item() 
                                    for s, e in zip(secret_images, extracted_secrets)) / len(secret_images)
                    ssim_secret = sum(self.metrics.ssim(s, e).item() 
                                    for s, e in zip(secret_images, extracted_secrets)) / len(secret_images)
                else:
                    psnr_secret = self.metrics.psnr(secret_images, extracted_secrets).item()
                    ssim_secret = self.metrics.ssim(secret_images, extracted_secrets).item()
                
                # Accumulate metrics
                total_loss += loss.item()
                total_hiding_loss += loss_dict['hiding_loss'].item()
                total_extraction_loss += loss_dict['extraction_loss'].item()
                total_psnr_cover += psnr_cover
                total_psnr_secret += psnr_secret
                total_ssim_cover += ssim_cover
                total_ssim_secret += ssim_secret
                num_batches += 1
        
        # Calculate average metrics
        avg_metrics = {
            'loss': total_loss / num_batches,
            'hiding_loss': total_hiding_loss / num_batches,
            'extraction_loss': total_extraction_loss / num_batches,
            'psnr_cover': total_psnr_cover / num_batches,
            'psnr_secret': total_psnr_secret / num_batches,
            'ssim_cover': total_ssim_cover / num_batches,
            'ssim_secret': total_ssim_secret / num_batches
        }
        
        return avg_metrics
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.config['checkpoint_dir'], 'latest_checkpoint.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.config['checkpoint_dir'], 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"New best model saved with validation loss: {self.best_val_loss:.6f}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.config['epochs']} epochs...")
        
        for epoch in range(self.current_epoch, self.config['epochs']):
            self.current_epoch = epoch
            start_time = time.time()
            
            # Train for one epoch
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update learning rate
            self.scheduler.step()
            
            # Record losses
            self.train_losses.append(train_metrics['loss'])
            self.val_losses.append(val_metrics['loss'])
            
            # Log to tensorboard
            self.writer.add_scalar('Train/Loss_Epoch', train_metrics['loss'], epoch)
            self.writer.add_scalar('Train/PSNR_Cover_Epoch', train_metrics['psnr_cover'], epoch)
            self.writer.add_scalar('Train/PSNR_Secret_Epoch', train_metrics['psnr_secret'], epoch)
            self.writer.add_scalar('Train/SSIM_Cover_Epoch', train_metrics['ssim_cover'], epoch)
            self.writer.add_scalar('Train/SSIM_Secret_Epoch', train_metrics['ssim_secret'], epoch)
            
            self.writer.add_scalar('Val/Loss_Epoch', val_metrics['loss'], epoch)
            self.writer.add_scalar('Val/PSNR_Cover_Epoch', val_metrics['psnr_cover'], epoch)
            self.writer.add_scalar('Val/PSNR_Secret_Epoch', val_metrics['psnr_secret'], epoch)
            self.writer.add_scalar('Val/SSIM_Cover_Epoch', val_metrics['ssim_cover'], epoch)
            self.writer.add_scalar('Val/SSIM_Secret_Epoch', val_metrics['ssim_secret'], epoch)
            
            self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Check if this is the best model
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']
            
            # Save checkpoint
            if (epoch + 1) % self.config.get('save_freq', 10) == 0 or is_best:
                self.save_checkpoint(is_best)
            
            # Print epoch summary
            epoch_time = time.time() - start_time
            print(f"\nEpoch {epoch + 1}/{self.config['epochs']} - {epoch_time:.2f}s")
            print(f"Train Loss: {train_metrics['loss']:.6f} | Val Loss: {val_metrics['loss']:.6f}")
            print(f"Train PSNR (C/S): {train_metrics['psnr_cover']:.2f}/{train_metrics['psnr_secret']:.2f} dB")
            print(f"Val PSNR (C/S): {val_metrics['psnr_cover']:.2f}/{val_metrics['psnr_secret']:.2f} dB")
            print(f"Train SSIM (C/S): {train_metrics['ssim_cover']:.4f}/{train_metrics['ssim_secret']:.4f}")
            print(f"Val SSIM (C/S): {val_metrics['ssim_cover']:.4f}/{val_metrics['ssim_secret']:.4f}")
            print("-" * 80)
        
        print("Training completed!")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train TRPSteg Model')
    parser.add_argument('--config', type=str, default='config.json', help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--model_type', type=str, default='TRPSteg_H1', 
                       choices=['TRPSteg_H1', 'TRPSteg_H2', 'TRPSteg_Enc'],
                       help='Model type to train')
    
    args = parser.parse_args()
    
    # Load configuration
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        # Default configuration based on paper
        config = {
            'model_type': args.model_type,
            'img_size': 144,
            'num_secret_images': 1 if args.model_type != 'TRPSteg_H2' else 2,
            'batch_size': 8,
            'learning_rate': 0.0001,  # Paper specification
            'beta': 1.0,  # Paper specification
            'epochs': 200,  # Paper specification
            'lr_step_size': 50,
            'lr_gamma': 0.5,
            'data_dir': './data/imagenet',
            'use_synthetic': True,  # Use synthetic data by default
            'num_workers': 4,
            'checkpoint_dir': './checkpoints',
            'log_dir': './logs',
            'save_freq': 10
        }
        
        # Save default config
        os.makedirs(os.path.dirname(args.config), exist_ok=True)
        with open(args.config, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"Created default config file: {args.config}")
    
    # Override model type if specified
    config['model_type'] = args.model_type
    if args.model_type == 'TRPSteg_H2':
        config['num_secret_images'] = 2
    else:
        config['num_secret_images'] = 1
    
    # Create directories
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # Initialize trainer
    trainer = TRPStegTrainer(config)
    
    # Resume from checkpoint if specified
    if args.resume and os.path.exists(args.resume):
        trainer.load_checkpoint(args.resume)
    
    # Start training
    trainer.train()


if __name__ == '__main__':
    main()
