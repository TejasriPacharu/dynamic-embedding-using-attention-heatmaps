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
import matplotlib.pyplot as plt

from trpsteg_dynamic_model import create_dynamic_trpsteg_model, DynamicTRPStegLoss
from dataset import create_data_loaders, ImageQualityMetrics
from recursive_permutation import RecursivePermutation
from attention_heatmap import AttentionVisualizer


class DynamicTRPStegTrainer:
    """Enhanced trainer for Dynamic TRPSteg with visualization."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # CPU/GPU optimization
        if self.device.type == 'cpu':
            config['batch_size'] = min(config.get('batch_size', 2), 2)  # Limit for CPU
            config['num_workers'] = min(config.get('num_workers', 1), 1)  # Reduce for CPU
        
        print(f"Using device: {self.device}")
        print(f"Batch size: {config['batch_size']}")
        
        # Initialize model
        self.model = create_dynamic_trpsteg_model(config).to(self.device)
        
        # Initialize loss function
        self.criterion = DynamicTRPStegLoss(
            beta=config['beta'], 
            gamma=config.get('gamma', 0.5),
            strategy_weight=config.get('strategy_weight', 0.5)
        )
        
        # Initialize optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, 
            step_size=config.get('lr_step_size', 20), 
            gamma=config.get('lr_gamma', 0.8)
        )
        
        # Initialize data loaders
        self.train_loader, self.val_loader, self.test_loader = create_data_loaders(
            data_dir=config['data_dir'],
            batch_size=config['batch_size'],
            img_size=config['img_size'],
            num_secret_images=config.get('num_secret_images', 1),
            num_workers=config.get('num_workers', 1),
            use_synthetic=config.get('use_synthetic', True)  # Default to synthetic
        )
        
        # Initialize metrics and visualization
        self.metrics = ImageQualityMetrics()
        self.visualizer = AttentionVisualizer()
        
        # Initialize tensorboard writer
        self.writer = SummaryWriter(log_dir=config['log_dir'])
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        
        # Create visualization directory
        self.vis_dir = os.path.join(config['log_dir'], 'visualizations')
        os.makedirs(self.vis_dir, exist_ok=True)
        
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch with comprehensive logging."""
        self.model.train()
        
        total_loss = 0.0
        total_hiding_loss = 0.0
        total_extraction_loss_s1 = 0.0
        total_extraction_loss_s2 = 0.0
        total_psnr_cover = 0.0
        total_psnr_secret_s1 = 0.0
        total_psnr_secret_s2 = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch + 1}/{self.config["epochs"]}')
        
        for batch_idx, (cover_images, secret_images) in enumerate(pbar):
            cover_images = cover_images.to(self.device)
            
            if isinstance(secret_images, list):
                secret_images = [s.to(self.device) for s in secret_images]
            else:
                secret_images = secret_images.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            results = self.model(cover_images, secret_images, mode='complete')
            
            # Calculate loss
            loss, loss_dict = self.criterion(cover_images, results, secret_images)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                container_images = results['container_image']
                psnr_cover = self.metrics.psnr(cover_images, container_images).item()
                
                # Strategy 1 metrics
                psnr_secret_s1 = 0
                if 'extracted_strategy1' in results:
                    extracted_s1 = results['extracted_strategy1']
                    if isinstance(secret_images, list) and isinstance(extracted_s1, list):
                        psnr_secret_s1 = sum(self.metrics.psnr(s, e).item() 
                                           for s, e in zip(secret_images, extracted_s1)) / len(secret_images)
                    else:
                        psnr_secret_s1 = self.metrics.psnr(secret_images, extracted_s1).item()
                
                # Strategy 2 metrics
                psnr_secret_s2 = 0
                if 'extracted_strategy2' in results:
                    extracted_s2 = results['extracted_strategy2']
                    if isinstance(secret_images, list) and isinstance(extracted_s2, list):
                        psnr_secret_s2 = sum(self.metrics.psnr(s, e).item() 
                                           for s, e in zip(secret_images, extracted_s2)) / len(secret_images)
                    else:
                        psnr_secret_s2 = self.metrics.psnr(secret_images, extracted_s2).item()
            
            # Accumulate metrics
            total_loss += loss.item()
            total_hiding_loss += loss_dict.get('hiding_loss', torch.tensor(0)).item()
            total_extraction_loss_s1 += loss_dict.get('extraction_loss_s1', torch.tensor(0)).item()
            total_extraction_loss_s2 += loss_dict.get('extraction_loss_s2', torch.tensor(0)).item()
            total_psnr_cover += psnr_cover
            total_psnr_secret_s1 += psnr_secret_s1
            total_psnr_secret_s2 += psnr_secret_s2
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.6f}',
                'PSNR_C': f'{psnr_cover:.2f}',
                'PSNR_S1': f'{psnr_secret_s1:.2f}',
                'PSNR_S2': f'{psnr_secret_s2:.2f}'
            })
            
            # Save visualizations for first batch of each epoch
            if batch_idx == 0:
                self.save_epoch_visualizations(
                    cover_images, secret_images, results, self.current_epoch
                )
        
        # Calculate average metrics
        avg_metrics = {
            'loss': total_loss / num_batches,
            'hiding_loss': total_hiding_loss / num_batches,
            'extraction_loss_s1': total_extraction_loss_s1 / num_batches,
            'extraction_loss_s2': total_extraction_loss_s2 / num_batches,
            'psnr_cover': total_psnr_cover / num_batches,
            'psnr_secret_s1': total_psnr_secret_s1 / num_batches,
            'psnr_secret_s2': total_psnr_secret_s2 / num_batches
        }
        
        return avg_metrics
    
    def save_epoch_visualizations(self, cover_images, secret_images, results, epoch):
        """Save comprehensive visualizations for each epoch."""
        with torch.no_grad():
            # Take first image from batch
            cover_img = cover_images[0:1]
            if isinstance(secret_images, list):
                secret_img = secret_images[0][0:1]
            else:
                secret_img = secret_images[0:1]
            
            container_img = results['container_image'][0:1]
            attention_heatmap = results['attention_heatmap'][0:1]
            embedding_mask = results['embedding_mask'][0:1]
            
            # Create comprehensive visualization
            fig, axes = plt.subplots(3, 4, figsize=(16, 12))
            
            # Convert tensors to numpy
            cover_np = cover_img[0].cpu().numpy().transpose(1, 2, 0)
            secret_np = secret_img[0].cpu().numpy().transpose(1, 2, 0)
            container_np = container_img[0].cpu().numpy().transpose(1, 2, 0)
            attention_np = attention_heatmap[0, 0].cpu().numpy()
            mask_np = embedding_mask[0, 0].cpu().numpy()
            
            # Row 1: Original images
            axes[0, 0].imshow(np.clip(cover_np, 0, 1))
            axes[0, 0].set_title('Cover Image')
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(np.clip(secret_np, 0, 1))
            axes[0, 1].set_title('Secret Image')
            axes[0, 1].axis('off')
            
            # Apply encryption if enabled
            if self.config.get('use_encryption', False):
                rp = RecursivePermutation()
                encrypted_secret = rp.encrypt_batch(secret_img)
                encrypted_np = encrypted_secret[0].cpu().numpy().transpose(1, 2, 0)
                axes[0, 2].imshow(np.clip(encrypted_np, 0, 1))
                axes[0, 2].set_title('Encrypted Secret')
            else:
                axes[0, 2].imshow(np.clip(secret_np, 0, 1))
                axes[0, 2].set_title('Secret (No Encryption)')
            axes[0, 2].axis('off')
            
            axes[0, 3].imshow(np.clip(container_np, 0, 1))
            axes[0, 3].set_title('Container (Stego)')
            axes[0, 3].axis('off')
            
            # Row 2: Extracted secrets
            if 'extracted_strategy1' in results:
                extracted_s1 = results['extracted_strategy1'][0:1]
                extracted_s1_np = extracted_s1[0].cpu().numpy().transpose(1, 2, 0)
                axes[1, 0].imshow(np.clip(extracted_s1_np, 0, 1))
                axes[1, 0].set_title('Extracted Strategy 1')
            else:
                axes[1, 0].text(0.5, 0.5, 'Strategy 1\nNot Available', ha='center', va='center')
                axes[1, 0].set_title('Strategy 1')
            axes[1, 0].axis('off')
            
            if 'extracted_strategy2' in results:
                extracted_s2 = results['extracted_strategy2'][0:1]
                extracted_s2_np = extracted_s2[0].cpu().numpy().transpose(1, 2, 0)
                axes[1, 1].imshow(np.clip(extracted_s2_np, 0, 1))
                axes[1, 1].set_title('Extracted Strategy 2')
            else:
                axes[1, 1].text(0.5, 0.5, 'Strategy 2\nNot Available', ha='center', va='center')
                axes[1, 1].set_title('Strategy 2')
            axes[1, 1].axis('off')
            
            # Residual image (enhanced)
            residual = np.abs(cover_np - container_np) * 50
            axes[1, 2].imshow(np.clip(residual, 0, 1))
            axes[1, 2].set_title('Residual (×50)')
            axes[1, 2].axis('off')
            
            # Attention heatmap
            im1 = axes[1, 3].imshow(attention_np, cmap='hot')
            axes[1, 3].set_title('Attention Heatmap')
            axes[1, 3].axis('off')
            plt.colorbar(im1, ax=axes[1, 3], fraction=0.046, pad=0.04)
            
            # Row 3: Analysis
            # Embedding mask
            im2 = axes[2, 0].imshow(mask_np, cmap='viridis')
            axes[2, 0].set_title('Embedding Mask')
            axes[2, 0].axis('off')
            plt.colorbar(im2, ax=axes[2, 0], fraction=0.046, pad=0.04)
            
            # Mask overlay
            axes[2, 1].imshow(np.clip(cover_np, 0, 1))
            axes[2, 1].imshow(mask_np, cmap='viridis', alpha=0.4)
            axes[2, 1].set_title('Mask Overlay')
            axes[2, 1].axis('off')
            
            # Histogram comparison
            axes[2, 2].hist(cover_np.flatten(), bins=50, alpha=0.7, label='Cover', color='blue')
            axes[2, 2].hist(container_np.flatten(), bins=50, alpha=0.7, label='Container', color='red')
            axes[2, 2].set_title('Histogram Comparison')
            axes[2, 2].legend()
            
            # Metrics text
            psnr_cover = self.metrics.psnr(cover_img, container_img).item()
            ssim_cover = self.metrics.ssim(cover_img, container_img).item()
            
            metrics_text = f"Epoch {epoch + 1}\n"
            metrics_text += f"Cover PSNR: {psnr_cover:.2f} dB\n"
            metrics_text += f"Cover SSIM: {ssim_cover:.4f}\n"
            
            if 'extracted_strategy1' in results:
                psnr_s1 = self.metrics.psnr(secret_img, results['extracted_strategy1'][0:1]).item()
                metrics_text += f"S1 PSNR: {psnr_s1:.2f} dB\n"
            
            if 'extracted_strategy2' in results:
                psnr_s2 = self.metrics.psnr(secret_img, results['extracted_strategy2'][0:1]).item()
                metrics_text += f"S2 PSNR: {psnr_s2:.2f} dB\n"
            
            axes[2, 3].text(0.1, 0.5, metrics_text, fontsize=10, verticalalignment='center')
            axes[2, 3].set_title('Metrics')
            axes[2, 3].axis('off')
            
            plt.suptitle(f'Dynamic TRPSteg - Epoch {epoch + 1}', fontsize=16)
            plt.tight_layout()
            
            # Save visualization
            save_path = os.path.join(self.vis_dir, f'epoch_{epoch + 1:03d}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"Visualization saved: {save_path}")
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0.0
        total_psnr_cover = 0.0
        total_psnr_secret_s1 = 0.0
        total_psnr_secret_s2 = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for cover_images, secret_images in tqdm(self.val_loader, desc='Validation'):
                cover_images = cover_images.to(self.device)
                
                if isinstance(secret_images, list):
                    secret_images = [s.to(self.device) for s in secret_images]
                else:
                    secret_images = secret_images.to(self.device)
                
                # Forward pass
                results = self.model(cover_images, secret_images, mode='complete')
                
                # Calculate loss
                loss, _ = self.criterion(cover_images, results, secret_images)
                
                # Calculate metrics
                container_images = results['container_image']
                psnr_cover = self.metrics.psnr(cover_images, container_images).item()
                
                psnr_secret_s1 = 0
                if 'extracted_strategy1' in results:
                    extracted_s1 = results['extracted_strategy1']
                    if isinstance(secret_images, list) and isinstance(extracted_s1, list):
                        psnr_secret_s1 = sum(self.metrics.psnr(s, e).item() 
                                           for s, e in zip(secret_images, extracted_s1)) / len(secret_images)
                    else:
                        psnr_secret_s1 = self.metrics.psnr(secret_images, extracted_s1).item()
                
                psnr_secret_s2 = 0
                if 'extracted_strategy2' in results:
                    extracted_s2 = results['extracted_strategy2']
                    if isinstance(secret_images, list) and isinstance(extracted_s2, list):
                        psnr_secret_s2 = sum(self.metrics.psnr(s, e).item() 
                                           for s, e in zip(secret_images, extracted_s2)) / len(secret_images)
                    else:
                        psnr_secret_s2 = self.metrics.psnr(secret_images, extracted_s2).item()
                
                # Accumulate metrics
                total_loss += loss.item()
                total_psnr_cover += psnr_cover
                total_psnr_secret_s1 += psnr_secret_s1
                total_psnr_secret_s2 += psnr_secret_s2
                num_batches += 1
        
        # Calculate average metrics
        avg_metrics = {
            'loss': total_loss / num_batches,
            'psnr_cover': total_psnr_cover / num_batches,
            'psnr_secret_s1': total_psnr_secret_s1 / num_batches,
            'psnr_secret_s2': total_psnr_secret_s2 / num_batches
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
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.config['checkpoint_dir'], 'latest_checkpoint.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.config['checkpoint_dir'], 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"New best model saved: {self.best_val_loss:.6f}")
    
    def train(self):
        """Main training loop."""
        print(f"Starting Dynamic TRPSteg training for {self.config['epochs']} epochs...")
        
        for epoch in range(self.current_epoch, self.config['epochs']):
            self.current_epoch = epoch
            start_time = time.time()
            
            # Train for one epoch
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update learning rate
            self.scheduler.step()
            
            # Log to tensorboard
            self.writer.add_scalar('Train/Loss', train_metrics['loss'], epoch)
            self.writer.add_scalar('Train/PSNR_Cover', train_metrics['psnr_cover'], epoch)
            self.writer.add_scalar('Train/PSNR_Secret_S1', train_metrics['psnr_secret_s1'], epoch)
            self.writer.add_scalar('Train/PSNR_Secret_S2', train_metrics['psnr_secret_s2'], epoch)
            
            self.writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
            self.writer.add_scalar('Val/PSNR_Cover', val_metrics['psnr_cover'], epoch)
            self.writer.add_scalar('Val/PSNR_Secret_S1', val_metrics['psnr_secret_s1'], epoch)
            self.writer.add_scalar('Val/PSNR_Secret_S2', val_metrics['psnr_secret_s2'], epoch)
            
            self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Check if this is the best model
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']
            
            # Save checkpoint
            if (epoch + 1) % self.config.get('save_freq', 5) == 0 or is_best:
                self.save_checkpoint(is_best)
            
            # Print epoch summary
            epoch_time = time.time() - start_time
            print(f"\nEpoch {epoch + 1}/{self.config['epochs']} - {epoch_time:.2f}s")
            print(f"Train Loss: {train_metrics['loss']:.6f} | Val Loss: {val_metrics['loss']:.6f}")
            print(f"Cover PSNR: {val_metrics['psnr_cover']:.2f} dB")
            print(f"Secret PSNR S1/S2: {val_metrics['psnr_secret_s1']:.2f}/{val_metrics['psnr_secret_s2']:.2f} dB")
            print("-" * 80)
        
        print("Training completed!")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train Dynamic TRPSteg Model')
    parser.add_argument('--config', type=str, default='config_dynamic.json', help='Path to config file')
    parser.add_argument('--model_type', type=str, default='DynamicTRPSteg_H1', 
                       choices=['DynamicTRPSteg_H1', 'DynamicTRPSteg_H2', 'DynamicTRPSteg_Enc'],
                       help='Model type to train')
    
    args = parser.parse_args()
    
    # Load or create configuration
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        # CPU/GPU optimized configuration
        config = {
            'model_type': args.model_type,
            'img_size': 144,
            'embed_dim': 48,  # Reduced for CPU efficiency
            'num_secret_images': 1 if args.model_type != 'DynamicTRPSteg_H2' else 2,
            'use_encryption': args.model_type == 'DynamicTRPSteg_Enc',
            'batch_size': 2,  # Further reduced for CPU
            'learning_rate': 0.0001,
            'beta': 1.0,
            'gamma': 0.5,
            'strategy_weight': 0.5,
            'epochs': 50,  # Reduced for faster training
            'lr_step_size': 20,
            'lr_gamma': 0.8,
            'data_dir': './data/imagenet',
            'use_synthetic': True,
            'num_workers': 1,  # Reduced for CPU
            'checkpoint_dir': './checkpoints_dynamic',
            'log_dir': './logs_dynamic',
            'save_freq': 5,
            'window_size': 6,  # Changed to 6 to divide evenly into 36 (36/6=6)
            'patch_size': 4
        }
        
        # Save config
        config_dir = os.path.dirname(args.config)
        if config_dir:  # Only create directory if there's a directory path
            os.makedirs(config_dir, exist_ok=True)
        with open(args.config, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"Created config file: {args.config}")
    
    # Override model type
    config['model_type'] = args.model_type
    if args.model_type == 'DynamicTRPSteg_H2':
        config['num_secret_images'] = 2
    else:
        config['num_secret_images'] = 1
    
    config['use_encryption'] = args.model_type == 'DynamicTRPSteg_Enc'
    
    # Create directories
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # Initialize trainer
    trainer = DynamicTRPStegTrainer(config)
    
    # Start training
    trainer.train()


if __name__ == '__main__':
    main()
