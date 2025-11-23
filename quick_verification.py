#!/usr/bin/env python3
"""
Quick verification script to ensure all improvements are working.
"""

import torch
import torch.nn as nn
from trpsteg_dynamic_model import (
    create_dynamic_trpsteg_model, 
    DynamicTRPStegLoss,
    SharedAttentionExtractionNetwork,
    AttentionGuidedExtractionNetwork
)

def verify_improvements():
    """Verify all improvements are properly implemented."""
    
    print("🔍 VERIFYING ALL IMPROVEMENTS...")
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
    
    # 1. Verify model creation
    print("\n1️⃣ Testing model creation...")
    try:
        model = create_dynamic_trpsteg_model(config).to(device)
        print("✅ Model created successfully")
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False
    
    # 2. Verify extraction networks exist
    print("\n2️⃣ Checking extraction networks...")
    
    # Check Strategy 1
    if hasattr(model, 'extraction_network_strategy1'):
        strategy1 = model.extraction_network_strategy1
        
        # Check improved components
        if hasattr(strategy1, 'residual_extractor'):
            print("✅ Strategy 1: residual_extractor found")
        else:
            print("❌ Strategy 1: residual_extractor missing")
            return False
            
        if hasattr(strategy1, 'attention_guided_refinement'):
            print("✅ Strategy 1: attention_guided_refinement found")
        else:
            print("❌ Strategy 1: attention_guided_refinement missing")
            return False
            
        if hasattr(strategy1, 'final_reconstruction'):
            print("✅ Strategy 1: final_reconstruction found")
        else:
            print("❌ Strategy 1: final_reconstruction missing")
            return False
    else:
        print("❌ Strategy 1 network missing")
        return False
    
    # Check Strategy 2
    if hasattr(model, 'extraction_network_strategy2'):
        strategy2 = model.extraction_network_strategy2
        
        # Check improved components
        if hasattr(strategy2, 'multi_scale_fusion'):
            print("✅ Strategy 2: multi_scale_fusion found")
        else:
            print("❌ Strategy 2: multi_scale_fusion missing")
            return False
            
        if hasattr(strategy2, 'secret_reconstruction'):
            print("✅ Strategy 2: secret_reconstruction found")
        else:
            print("❌ Strategy 2: secret_reconstruction missing")
            return False
    else:
        print("❌ Strategy 2 network missing")
        return False
    
    # 3. Verify loss function improvements
    print("\n3️⃣ Checking improved loss function...")
    
    try:
        criterion = DynamicTRPStegLoss(beta=2.0, gamma=0.5, perceptual_weight=0.1)
        
        # Check if it has improved components
        if hasattr(criterion, 'huber_loss'):
            print("✅ Huber loss found")
        else:
            print("❌ Huber loss missing")
            return False
            
        if hasattr(criterion, 'l1_loss'):
            print("✅ L1 loss found")
        else:
            print("❌ L1 loss missing")
            return False
            
        if hasattr(criterion, 'perceptual_loss'):
            print("✅ Perceptual loss method found")
        else:
            print("❌ Perceptual loss method missing")
            return False
            
        # Check beta value
        if criterion.beta == 2.0:
            print("✅ Beta parameter correctly set to 2.0")
        else:
            print(f"❌ Beta parameter incorrect: {criterion.beta}")
            return False
            
    except Exception as e:
        print(f"❌ Loss function error: {e}")
        return False
    
    # 4. Test forward pass
    print("\n4️⃣ Testing forward pass...")
    
    try:
        batch_size = 2
        cover_image = torch.rand(batch_size, 3, 144, 144).to(device)
        secret_image = torch.rand(batch_size, 3, 144, 144).to(device)
        
        with torch.no_grad():
            results = model(cover_image, secret_image, mode='complete')
        
        # Check results
        required_keys = ['container_image', 'attention_heatmap', 'embedding_mask', 
                        'extracted_strategy1', 'extracted_strategy2']
        
        for key in required_keys:
            if key in results:
                print(f"✅ {key} in results")
            else:
                print(f"❌ {key} missing from results")
                return False
                
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        return False
    
    # 5. Test loss calculation
    print("\n5️⃣ Testing loss calculation...")
    
    try:
        loss, loss_dict = criterion(cover_image, results, secret_image)
        
        # Check loss components
        expected_losses = ['hiding_loss', 'extraction_loss_s1', 'extraction_loss_s2',
                          'mse_loss_s1', 'l1_loss_s1', 'perceptual_loss_s1',
                          'mse_loss_s2', 'l1_loss_s2', 'perceptual_loss_s2',
                          'total_extraction_loss', 'total_loss']
        
        for loss_name in expected_losses:
            if loss_name in loss_dict:
                print(f"✅ {loss_name} calculated")
            else:
                print(f"❌ {loss_name} missing")
                return False
                
        print(f"✅ Total loss: {loss.item():.6f}")
        
    except Exception as e:
        print(f"❌ Loss calculation failed: {e}")
        return False
    
    # 6. Test gradient flow
    print("\n6️⃣ Testing gradient flow...")
    
    try:
        model.train()
        
        # Forward pass with gradients
        results = model(cover_image, secret_image, mode='complete')
        loss, _ = criterion(cover_image, results, secret_image)
        
        # Backward pass
        loss.backward()
        
        # Check gradients
        grad_count = 0
        for param in model.parameters():
            if param.grad is not None and param.grad.norm() > 0:
                grad_count += 1
        
        if grad_count > 0:
            print(f"✅ Gradients flowing to {grad_count} parameters")
        else:
            print("❌ No gradients detected")
            return False
            
    except Exception as e:
        print(f"❌ Gradient test failed: {e}")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 ALL VERIFICATIONS PASSED!")
    print("🚀 Ready for training with improved extraction networks!")
    print("=" * 50)
    
    return True

if __name__ == "__main__":
    success = verify_improvements()
    if not success:
        print("\n❌ VERIFICATION FAILED - Please check the issues above")
        exit(1)
    else:
        print("\n✅ VERIFICATION SUCCESSFUL - All improvements working!")
        exit(0)
