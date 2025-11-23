#!/usr/bin/env python3
"""
Test script for improved extraction networks.
"""

import torch
import torch.nn as nn
from trpsteg_dynamic_model import create_dynamic_trpsteg_model, DynamicTRPStegLoss
from dataset import ImageQualityMetrics

def test_improved_extraction():
    """Test the improved extraction networks."""
    
    print("=" * 60)
    print("TESTING IMPROVED EXTRACTION NETWORKS")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Test configuration
    config = {
        'model_type': 'DynamicTRPSteg_H1',
        'img_size': 144,
        'embed_dim': 48,
        'window_size': 6
    }
    
    # Create model with improved extraction networks
    model = create_dynamic_trpsteg_model(config).to(device)
    
    # Create improved loss function
    criterion = DynamicTRPStegLoss(beta=2.0, gamma=0.5, perceptual_weight=0.1)
    
    # Create test data
    batch_size = 2
    cover_image = torch.rand(batch_size, 3, 144, 144).to(device)
    secret_image = torch.rand(batch_size, 3, 144, 144).to(device)
    
    print(f"Input shapes:")
    print(f"  Cover: {cover_image.shape}")
    print(f"  Secret: {secret_image.shape}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    with torch.no_grad():
        results = model(cover_image, secret_image, mode='complete')
    
    print("Forward pass successful!")
    print(f"Results keys: {list(results.keys())}")
    
    # Check output shapes
    for key, value in results.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
        elif isinstance(value, (list, tuple)):
            print(f"  {key}: {[v.shape for v in value]}")
    
    # Test loss calculation
    print("\nTesting improved loss function...")
    loss, loss_dict = criterion(cover_image, results, secret_image)
    
    print(f"Total loss: {loss.item():.6f}")
    print("Loss components:")
    for key, value in loss_dict.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.item():.6f}")
    
    # Test metrics
    print("\nTesting metrics...")
    metrics = ImageQualityMetrics()
    
    container_image = results['container_image']
    
    # Hiding quality
    psnr_hiding = metrics.psnr(cover_image, container_image)
    ssim_hiding = metrics.ssim(cover_image, container_image)
    
    print(f"Hiding quality:")
    print(f"  PSNR: {psnr_hiding.item():.2f} dB")
    print(f"  SSIM: {ssim_hiding.item():.4f}")
    
    # Extraction quality
    if 'extracted_strategy1' in results:
        extracted_s1 = results['extracted_strategy1']
        psnr_s1 = metrics.psnr(secret_image, extracted_s1)
        ssim_s1 = metrics.ssim(secret_image, extracted_s1)
        print(f"Strategy 1 extraction:")
        print(f"  PSNR: {psnr_s1.item():.2f} dB")
        print(f"  SSIM: {ssim_s1.item():.4f}")
    
    if 'extracted_strategy2' in results:
        extracted_s2 = results['extracted_strategy2']
        psnr_s2 = metrics.psnr(secret_image, extracted_s2)
        ssim_s2 = metrics.ssim(secret_image, extracted_s2)
        print(f"Strategy 2 extraction:")
        print(f"  PSNR: {psnr_s2.item():.2f} dB")
        print(f"  SSIM: {ssim_s2.item():.4f}")
    
    # Test gradient flow
    print("\nTesting gradient flow...")
    model.train()
    
    # Forward pass with gradients
    results = model(cover_image, secret_image, mode='complete')
    loss, _ = criterion(cover_image, results, secret_image)
    
    # Backward pass
    loss.backward()
    
    # Check gradients
    total_grad_norm = 0
    param_count = 0
    
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.data.norm(2)
            total_grad_norm += grad_norm.item() ** 2
            param_count += 1
    
    total_grad_norm = total_grad_norm ** (1. / 2)
    
    print(f"Gradient statistics:")
    print(f"  Parameters with gradients: {param_count}")
    print(f"  Total gradient norm: {total_grad_norm:.6f}")
    
    if total_grad_norm > 0:
        print("✓ Gradients are flowing properly!")
    else:
        print("✗ No gradients detected!")
    
    # Model statistics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    return model, results, loss_dict

if __name__ == "__main__":
    test_improved_extraction()
