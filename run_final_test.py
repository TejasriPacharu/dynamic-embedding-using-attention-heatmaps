#!/usr/bin/env python3

import torch
from trpsteg_dynamic_model import create_dynamic_trpsteg_model, DynamicTRPStegLoss

print("🎨 FINAL VERIFICATION - COLOR DISTORTION FIXES")
print("=" * 50)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

config = {
    'model_type': 'DynamicTRPSteg_H1',
    'img_size': 144,
    'embed_dim': 48,
    'window_size': 6
}

try:
    # Create model and loss
    model = create_dynamic_trpsteg_model(config).to(device)
    criterion = DynamicTRPStegLoss(beta=2.0, gamma=0.5, perceptual_weight=0.2)
    
    # Test data
    batch_size = 2
    cover_image = torch.rand(batch_size, 3, 144, 144).to(device)
    secret_image = torch.rand(batch_size, 3, 144, 144).to(device)
    
    print("✅ Model created successfully")
    
    # Test forward pass
    with torch.no_grad():
        results = model(cover_image, secret_image, mode='complete')
    
    print("✅ Forward pass successful")
    print(f"  Container: {results['container_image'].shape}")
    print(f"  Strategy 1: {results['extracted_strategy1'].shape}")
    print(f"  Strategy 2: {results['extracted_strategy2'].shape}")
    
    # Test loss with color components
    loss, loss_dict = criterion(cover_image, results, secret_image)
    
    print("✅ Loss calculation successful")
    print(f"  Total loss: {loss.item():.6f}")
    
    # Check color losses
    color_losses = ['color_fidelity_loss_s1', 'saturation_loss_s1', 
                   'color_fidelity_loss_s2', 'saturation_loss_s2']
    
    all_present = True
    for loss_name in color_losses:
        if loss_name in loss_dict:
            print(f"  ✅ {loss_name}: {loss_dict[loss_name].item():.6f}")
        else:
            print(f"  ❌ Missing: {loss_name}")
            all_present = False
    
    # Check architecture
    s1_has_color_correction = hasattr(model.extraction_network_strategy1, 'color_correction')
    s2_has_color_correction = hasattr(model.extraction_network_strategy2, 'color_correction')
    
    print(f"✅ Strategy 1 color correction: {'Present' if s1_has_color_correction else 'Missing'}")
    print(f"✅ Strategy 2 color correction: {'Present' if s2_has_color_correction else 'Missing'}")
    
    if all_present and s1_has_color_correction and s2_has_color_correction:
        print("\n🎉 ALL COLOR FIXES VERIFIED SUCCESSFULLY!")
        print("\n🚀 READY FOR RETRAINING!")
        print("Expected improvements:")
        print("  • Vibrant, colorful extracted images")
        print("  • Better color saturation")
        print("  • Improved PSNR (25-30 dB)")
        print("\nStart training: python train_dynamic.py --model_type DynamicTRPSteg_H1")
    else:
        print("\n❌ Some issues found")
        
except Exception as e:
    print(f"\n❌ Test failed: {e}")
    import traceback
    traceback.print_exc()
