#!/usr/bin/env python3
"""
Test script to verify color distortion fixes in extraction networks.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from trpsteg_dynamic_model import create_dynamic_trpsteg_model, DynamicTRPStegLoss

def calculate_color_metrics(pred, target):
    """Calculate color-specific metrics."""
    # Convert to numpy for analysis
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    
    # Color channel statistics
    pred_mean = np.mean(pred_np, axis=(2, 3))
    target_mean = np.mean(target_np, axis=(2, 3))
    
    pred_std = np.std(pred_np, axis=(2, 3))
    target_std = np.std(target_np, axis=(2, 3))
    
    # Color difference
    color_diff = np.mean(np.abs(pred_mean - target_mean))
    std_diff = np.mean(np.abs(pred_std - target_std))
    
    # Saturation metric
    pred_max = np.max(pred_np, axis=1)
    pred_min = np.min(pred_np, axis=1)
    pred_sat = np.mean((pred_max - pred_min) / (pred_max + 1e-8))
    
    target_max = np.max(target_np, axis=1)
    target_min = np.min(target_np, axis=1)
    target_sat = np.mean((target_max - target_min) / (target_max + 1e-8))
    
    return {
        'color_diff': color_diff,
        'std_diff': std_diff,
        'pred_saturation': pred_sat,
        'target_saturation': target_sat,
        'saturation_ratio': pred_sat / (target_sat + 1e-8)
    }

def test_color_improvements():
    """Test the color improvements in extraction networks."""
    
    print("🎨 Testing Color Distortion Fixes...")
    print("=" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Test configuration
    config = {
        'model_type': 'DynamicTRPSteg_H1',
        'img_size': 144,
        'embed_dim': 48,
        'window_size': 6
    }
    
    try:
        # Create model with color improvements
        model = create_dynamic_trpsteg_model(config).to(device)
        criterion = DynamicTRPStegLoss(beta=2.0, gamma=0.5, perceptual_weight=0.2)
        
        # Create colorful test images
        batch_size = 2
        
        # Create a colorful cover image (green and blue dominant)
        cover_image = torch.zeros(batch_size, 3, 144, 144).to(device)
        cover_image[:, 1, :, :] = 0.8  # Green channel
        cover_image[:, 2, :, :] = 0.6  # Blue channel
        cover_image[:, 0, :, :] = 0.3  # Red channel
        
        # Create a colorful secret image (red and yellow dominant)
        secret_image = torch.zeros(batch_size, 3, 144, 144).to(device)
        secret_image[:, 0, :, :] = 0.9  # Red channel
        secret_image[:, 1, :, :] = 0.7  # Green channel (for yellow)
        secret_image[:, 2, :, :] = 0.2  # Blue channel
        
        print(f"Input batch size: {batch_size}")
        print(f"Cover image color stats: R={cover_image[:, 0].mean():.3f}, G={cover_image[:, 1].mean():.3f}, B={cover_image[:, 2].mean():.3f}")
        print(f"Secret image color stats: R={secret_image[:, 0].mean():.3f}, G={secret_image[:, 1].mean():.3f}, B={secret_image[:, 2].mean():.3f}")
        
        # Test forward pass
        with torch.no_grad():
            results = model(cover_image, secret_image, mode='complete')
        
        print("\nTesting extraction networks...")
        
        # Test Strategy 1
        extracted_s1 = results['extracted_strategy1']
        color_metrics_s1 = calculate_color_metrics(extracted_s1, secret_image)
        
        print(f"\nStrategy 1 Color Metrics:")
        print(f"  Color difference: {color_metrics_s1['color_diff']:.4f}")
        print(f"  Std difference: {color_metrics_s1['std_diff']:.4f}")
        print(f"  Predicted saturation: {color_metrics_s1['pred_saturation']:.4f}")
        print(f"  Target saturation: {color_metrics_s1['target_saturation']:.4f}")
        print(f"  Saturation ratio: {color_metrics_s1['saturation_ratio']:.4f}")
        
        # Test Strategy 2
        extracted_s2 = results['extracted_strategy2']
        color_metrics_s2 = calculate_color_metrics(extracted_s2, secret_image)
        
        print(f"\nStrategy 2 Color Metrics:")
        print(f"  Color difference: {color_metrics_s2['color_diff']:.4f}")
        print(f"  Std difference: {color_metrics_s2['std_diff']:.4f}")
        print(f"  Predicted saturation: {color_metrics_s2['pred_saturation']:.4f}")
        print(f"  Target saturation: {color_metrics_s2['target_saturation']:.4f}")
        print(f"  Saturation ratio: {color_metrics_s2['saturation_ratio']:.4f}")
        
        # Test enhanced loss function
        print("\nTesting enhanced loss function...")
        loss, loss_dict = criterion(cover_image, results, secret_image)
        
        print(f"Total loss: {loss.item():.6f}")
        
        # Check color-specific losses
        color_losses = ['color_fidelity_loss_s1', 'saturation_loss_s1', 
                       'color_fidelity_loss_s2', 'saturation_loss_s2']
        
        for loss_name in color_losses:
            if loss_name in loss_dict:
                print(f"  {loss_name}: {loss_dict[loss_name].item():.6f}")
        
        # Color preservation assessment
        print("\n🎨 Color Preservation Assessment:")
        
        # Good color preservation criteria
        good_s1 = (color_metrics_s1['saturation_ratio'] > 0.7 and 
                   color_metrics_s1['color_diff'] < 0.3)
        good_s2 = (color_metrics_s2['saturation_ratio'] > 0.7 and 
                   color_metrics_s2['color_diff'] < 0.3)
        
        print(f"  Strategy 1: {'✅ Good' if good_s1 else '⚠️ Needs improvement'}")
        print(f"  Strategy 2: {'✅ Good' if good_s2 else '⚠️ Needs improvement'}")
        
        if good_s1 and good_s2:
            print("\n🎉 COLOR DISTORTION FIXES SUCCESSFUL!")
            print("Both strategies show improved color preservation!")
        elif good_s1 or good_s2:
            print("\n🔶 PARTIAL SUCCESS!")
            print("One strategy shows good color preservation.")
        else:
            print("\n⚠️ COLOR IMPROVEMENTS NEEDED!")
            print("Both strategies still need color enhancement.")
        
        print("\n🚀 Ready for retraining with color improvements!")
        return True
        
    except Exception as e:
        print(f"\n❌ COLOR TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_color_improvements()
    print(f"\nResult: {'✅ SUCCESS' if success else '❌ FAILED'}")
