#!/usr/bin/env python3
"""
Quick test to verify batch dimension fix.
"""

import torch
from trpsteg_dynamic_model import create_dynamic_trpsteg_model, DynamicTRPStegLoss

def test_batch_fix():
    """Test if the batch dimension issue is fixed."""
    
    print("🔧 Testing batch dimension fix...")
    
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
        # Create model
        model = create_dynamic_trpsteg_model(config).to(device)
        criterion = DynamicTRPStegLoss(beta=2.0, gamma=0.5, perceptual_weight=0.1)
        
        # Create test data
        batch_size = 2
        cover_image = torch.rand(batch_size, 3, 144, 144).to(device)
        secret_image = torch.rand(batch_size, 3, 144, 144).to(device)
        
        print(f"Input batch size: {batch_size}")
        
        # Test forward pass
        with torch.no_grad():
            results = model(cover_image, secret_image, mode='complete')
        
        # Check batch dimensions
        print("\nChecking batch dimensions:")
        for key, value in results.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape} (batch={value.shape[0]})")
        
        # Test loss calculation (this was failing before)
        print("\nTesting loss calculation...")
        loss, loss_dict = criterion(cover_image, results, secret_image)
        
        print(f"✅ Loss calculation successful: {loss.item():.6f}")
        
        # Check specific loss components
        key_losses = ['hiding_loss', 'extraction_loss_s1', 'extraction_loss_s2', 
                     'attention_consistency_loss', 'total_loss']
        
        for key in key_losses:
            if key in loss_dict:
                print(f"  {key}: {loss_dict[key].item():.6f}")
        
        print("\n🎉 BATCH DIMENSION FIX SUCCESSFUL!")
        return True
        
    except Exception as e:
        print(f"\n❌ BATCH DIMENSION FIX FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_batch_fix()
    if success:
        print("\n✅ Ready to run full training!")
    else:
        print("\n❌ Still has issues - check the error above")
