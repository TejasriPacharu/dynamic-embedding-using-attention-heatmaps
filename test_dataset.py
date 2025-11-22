#!/usr/bin/env python3
"""
Test script to verify dataset loading with the new directory structure.
Run this to check if your dataset/train, dataset/val, dataset/test structure works correctly.
"""

import os
import sys
import torch
from dataset import create_data_loaders, ImageNetSteganographyDataset

def test_dataset_structure():
    """Test the dataset directory structure and loading."""
    
    # Test with your dataset directory
    data_dir = './dataset'
    
    print("=" * 70)
    print("DYNAMIC TRPSTEG DATASET TESTING")
    print("=" * 70)
    
    # Check if directory structure exists
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')
    
    print(f"Checking directory structure at: {os.path.abspath(data_dir)}")
    print(f"Train directory exists: {os.path.exists(train_dir)}")
    print(f"Val directory exists: {os.path.exists(val_dir)}")
    print(f"Test directory exists: {os.path.exists(test_dir)}")
    
    # Count images in each directory
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP')
    
    if os.path.exists(train_dir):
        train_files = []
        for root, dirs, files in os.walk(train_dir):
            for file in files:
                if file.lower().endswith(image_extensions):
                    train_files.append(os.path.join(root, file))
        print(f"Images in train directory: {len(train_files)}")
        if train_files:
            print(f"Sample train files: {[os.path.basename(f) for f in train_files[:3]]}")
    else:
        print("Train directory not found!")
    
    if os.path.exists(val_dir):
        val_files = []
        for root, dirs, files in os.walk(val_dir):
            for file in files:
                if file.lower().endswith(image_extensions):
                    val_files.append(os.path.join(root, file))
        print(f"Images in val directory: {len(val_files)}")
        if val_files:
            print(f"Sample val files: {[os.path.basename(f) for f in val_files[:3]]}")
    else:
        print("Val directory not found!")
    
    if os.path.exists(test_dir):
        test_files = []
        for root, dirs, files in os.walk(test_dir):
            for file in files:
                if file.lower().endswith(image_extensions):
                    test_files.append(os.path.join(root, file))
        print(f"Images in test directory: {len(test_files)}")
        if test_files:
            print(f"Sample test files: {[os.path.basename(f) for f in test_files[:3]]}")
    else:
        print("Test directory not found!")
    
    print("\n" + "=" * 70)
    print("TESTING DATA LOADERS")
    print("=" * 70)
    
    try:
        # Test creating data loaders
        print("Creating data loaders...")
        train_loader, val_loader, test_loader = create_data_loaders(
            data_dir=data_dir,
            batch_size=2,
            img_size=144,
            num_secret_images=1,
            num_workers=0,  # Use 0 for testing to avoid multiprocessing issues
            use_synthetic=False  # Try real dataset first
        )
        
        print("✓ Data loaders created successfully!")
        
        # Test loading a batch from each loader
        print("\nTesting batch loading...")
        
        # Test train loader
        try:
            print("Loading train batch...")
            train_batch = next(iter(train_loader))
            cover_imgs, secret_imgs = train_batch
            print(f"✓ Train batch loaded successfully!")
            print(f"  - Cover images shape: {cover_imgs.shape}")
            print(f"  - Secret images shape: {secret_imgs.shape}")
            print(f"  - Cover range: [{cover_imgs.min():.3f}, {cover_imgs.max():.3f}]")
            print(f"  - Secret range: [{secret_imgs.min():.3f}, {secret_imgs.max():.3f}]")
        except Exception as e:
            print(f"✗ Error loading train batch: {e}")
        
        # Test val loader
        try:
            print("\nLoading val batch...")
            val_batch = next(iter(val_loader))
            cover_imgs, secret_imgs = val_batch
            print(f"✓ Val batch loaded successfully!")
            print(f"  - Cover images shape: {cover_imgs.shape}")
            print(f"  - Secret images shape: {secret_imgs.shape}")
        except Exception as e:
            print(f"✗ Error loading val batch: {e}")
        
        # Test test loader
        try:
            print("\nLoading test batch...")
            test_batch = next(iter(test_loader))
            cover_imgs, secret_imgs = test_batch
            print(f"✓ Test batch loaded successfully!")
            print(f"  - Cover images shape: {cover_imgs.shape}")
            print(f"  - Secret images shape: {secret_imgs.shape}")
        except Exception as e:
            print(f"✗ Error loading test batch: {e}")
            
    except Exception as e:
        print(f"✗ Error creating data loaders: {e}")
        print("This might be expected if the dataset directory doesn't exist.")
    
    print("\n" + "=" * 70)
    print("TESTING INDIVIDUAL DATASET CLASSES")
    print("=" * 70)
    
    try:
        # Test individual dataset
        print("Creating individual train dataset...")
        train_dataset = ImageNetSteganographyDataset(
            root_dir=data_dir,
            split='train',
            img_size=144,
            num_secret_images=1
        )
        
        print(f"✓ Train dataset created with {len(train_dataset)} images")
        
        # Test loading a single sample
        if len(train_dataset) > 0:
            print("Loading sample from train dataset...")
            cover_img, secret_img = train_dataset[0]
            print(f"✓ Sample loaded successfully!")
            print(f"  - Cover image shape: {cover_img.shape}")
            print(f"  - Secret image shape: {secret_img.shape}")
            print(f"  - Cover range: [{cover_img.min():.3f}, {cover_img.max():.3f}]")
            print(f"  - Secret range: [{secret_img.min():.3f}, {secret_img.max():.3f}]")
            
            # Test loading multiple samples
            print("\nTesting multiple samples...")
            for i in range(min(3, len(train_dataset))):
                cover, secret = train_dataset[i]
                print(f"  Sample {i+1}: Cover {cover.shape}, Secret {secret.shape}")
        
    except Exception as e:
        print(f"✗ Error creating individual dataset: {e}")
    
    print("\n" + "=" * 70)
    print("TESTING MULTIPLE SECRET IMAGES")
    print("=" * 70)
    
    try:
        # Test with multiple secret images
        print("Testing with 2 secret images...")
        train_loader_multi, val_loader_multi, test_loader_multi = create_data_loaders(
            data_dir=data_dir,
            batch_size=2,
            img_size=144,
            num_secret_images=2,
            num_workers=0,
            use_synthetic=False
        )
        
        print("✓ Multi-secret data loaders created successfully!")
        
        # Test loading a batch
        train_batch_multi = next(iter(train_loader_multi))
        cover_imgs, secret_imgs = train_batch_multi
        
        if isinstance(secret_imgs, list):
            print(f"✓ Multi-secret batch loaded successfully!")
            print(f"  - Cover images shape: {cover_imgs.shape}")
            print(f"  - Number of secret image batches: {len(secret_imgs)}")
            print(f"  - Secret batch shapes: {[s.shape for s in secret_imgs]}")
        else:
            print(f"✓ Single secret batch (fallback mode)")
            print(f"  - Cover images shape: {cover_imgs.shape}")
            print(f"  - Secret images shape: {secret_imgs.shape}")
            
    except Exception as e:
        print(f"✗ Error testing multiple secret images: {e}")
    
    print("\n" + "=" * 70)
    print("TESTING SYNTHETIC FALLBACK")
    print("=" * 70)
    
    try:
        # Test synthetic fallback
        print("Testing synthetic dataset fallback...")
        train_loader_synth, val_loader_synth, test_loader_synth = create_data_loaders(
            data_dir="./nonexistent_directory",
            batch_size=2,
            img_size=144,
            num_secret_images=1,
            num_workers=0,
            use_synthetic=False  # Should automatically fallback
        )
        
        print("✓ Synthetic fallback data loaders created successfully!")
        
        # Test loading a synthetic batch
        synth_batch = next(iter(train_loader_synth))
        cover_imgs, secret_imgs = synth_batch
        print(f"✓ Synthetic batch loaded successfully!")
        print(f"  - Cover images shape: {cover_imgs.shape}")
        print(f"  - Secret images shape: {secret_imgs.shape}")
        
    except Exception as e:
        print(f"✗ Error testing synthetic fallback: {e}")
    
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    # Summary
    dataset_exists = (os.path.exists(train_dir) and 
                     os.path.exists(val_dir) and 
                     os.path.exists(test_dir))
    
    if dataset_exists:
        print("✓ Dataset directory structure is correct")
        print("✓ Your training will use real images from the dataset directory")
        print("\nTo start training with your dataset, run:")
        print("  python train_dynamic.py --model_type DynamicTRPSteg_H1")
    else:
        print("⚠ Dataset directory structure not found")
        print("⚠ Training will use synthetic data (which is fine for testing)")
        print("\nTo use real images:")
        print("1. Create the directory structure: dataset/train, dataset/val, dataset/test")
        print("2. Add your images to each directory")
        print("3. Run this test again to verify")
    
    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)

def test_image_loading_performance():
    """Test image loading performance."""
    print("\n" + "=" * 70)
    print("PERFORMANCE TEST")
    print("=" * 70)
    
    data_dir = './dataset'
    
    try:
        import time
        
        # Test loading speed
        print("Testing image loading performance...")
        
        train_loader, _, _ = create_data_loaders(
            data_dir=data_dir,
            batch_size=4,
            img_size=144,
            num_secret_images=1,
            num_workers=0,
            use_synthetic=False
        )
        
        # Time loading 10 batches
        start_time = time.time()
        batch_count = 0
        
        for batch in train_loader:
            batch_count += 1
            if batch_count >= 10:
                break
        
        end_time = time.time()
        avg_time = (end_time - start_time) / batch_count
        
        print(f"✓ Loaded {batch_count} batches")
        print(f"✓ Average time per batch: {avg_time:.3f} seconds")
        print(f"✓ Estimated images per second: {4/avg_time:.1f}")  # batch_size=4
        
    except Exception as e:
        print(f"✗ Performance test failed: {e}")

if __name__ == "__main__":
    print("Starting Dynamic TRPSteg Dataset Tests...\n")
    
    # Run main tests
    test_dataset_structure()
    
    # Run performance test
    test_image_loading_performance()
    
    print("\nAll tests completed!")
