#!/usr/bin/env python3
"""
Debug script to check dataset loading issues.
"""

import os
import json
from dataset import create_data_loaders

def debug_dataset_loading():
    """Debug the dataset loading process."""
    
    print("=" * 60)
    print("DATASET LOADING DEBUG")
    print("=" * 60)
    
    # Check configuration
    config_file = './config_dynamic.json'
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        print("Current configuration:")
        print(f"  data_dir: {config.get('data_dir', 'NOT SET')}")
        print(f"  use_synthetic: {config.get('use_synthetic', 'NOT SET')}")
        
        data_dir = config.get('data_dir', './dataset')
        use_synthetic = config.get('use_synthetic', False)
    else:
        print("No config file found, using defaults")
        data_dir = './dataset'
        use_synthetic = False
    
    print(f"\nChecking dataset directory: {data_dir}")
    
    # Check directory structure
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')
    
    print(f"Train directory exists: {os.path.exists(train_dir)}")
    print(f"Val directory exists: {os.path.exists(val_dir)}")
    print(f"Test directory exists: {os.path.exists(test_dir)}")
    
    if os.path.exists(train_dir):
        train_files = [f for f in os.listdir(train_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        print(f"Images in train: {len(train_files)}")
    
    if os.path.exists(val_dir):
        val_files = [f for f in os.listdir(val_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        print(f"Images in val: {len(val_files)}")
    
    if os.path.exists(test_dir):
        test_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        print(f"Images in test: {len(test_files)}")
    
    print("\n" + "=" * 60)
    print("TESTING DATA LOADER CREATION")
    print("=" * 60)
    
    # Test data loader creation with debug output
    try:
        print(f"Calling create_data_loaders with:")
        print(f"  data_dir='{data_dir}'")
        print(f"  use_synthetic={use_synthetic}")
        
        train_loader, val_loader, test_loader = create_data_loaders(
            data_dir=data_dir,
            batch_size=2,
            img_size=144,
            num_secret_images=1,
            num_workers=0,
            use_synthetic=use_synthetic
        )
        
        print("✓ Data loaders created successfully!")
        
        # Test loading a batch
        print("\nTesting batch loading...")
        train_batch = next(iter(train_loader))
        cover_imgs, secret_imgs = train_batch
        
        print(f"Batch loaded:")
        print(f"  Cover shape: {cover_imgs.shape}")
        print(f"  Secret shape: {secret_imgs.shape}")
        print(f"  Cover range: [{cover_imgs.min():.3f}, {cover_imgs.max():.3f}]")
        print(f"  Secret range: [{secret_imgs.min():.3f}, {secret_imgs.max():.3f}]")
        
        # Check if images look synthetic (random noise has values close to 0.5)
        cover_mean = cover_imgs.mean().item()
        secret_mean = secret_imgs.mean().item()
        
        print(f"\nImage statistics:")
        print(f"  Cover mean: {cover_mean:.3f}")
        print(f"  Secret mean: {secret_mean:.3f}")
        
        if 0.4 < cover_mean < 0.6 and 0.4 < secret_mean < 0.6:
            print("⚠ WARNING: Images appear to be synthetic (random noise)")
            print("  Real images typically have means outside 0.4-0.6 range")
        else:
            print("✓ Images appear to be real (not synthetic noise)")
            
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_dataset_loading()
