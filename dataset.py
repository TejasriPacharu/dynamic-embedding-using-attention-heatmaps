import os
import torch
import torch.utils.data as data
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Tuple, Optional, List
import random


class ImageNetSteganographyDataset(data.Dataset):
    """
    Dataset for TRPSteg training using organized directory structure.
    Expects directory structure: dataset/train, dataset/val, dataset/test
    Provides cover and secret image pairs for steganography training.
    """
    
    def __init__(self, root_dir: str, split: str = 'train', img_size: int = 144, 
                 num_secret_images: int = 1, transform: Optional[transforms.Compose] = None):
        """
        Initialize dataset.
        
        Args:
            root_dir: Root directory containing dataset folder with train/val/test subdirs
            split: 'train', 'val', or 'test'
            img_size: Target image size (144x144 as per paper)
            num_secret_images: Number of secret images to hide (1 or 2)
            transform: Optional transforms to apply
        """
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        self.num_secret_images = num_secret_images
        
        # Default transforms if none provided
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                # Normalize to [0, 1] range (paper uses sigmoid output)
            ])
        else:
            self.transform = transform
        
        # Load image paths from the appropriate split directory
        self.image_paths = self._load_image_paths()
        
        # Validate dataset size
        self._validate_dataset_size()
    
    def _load_image_paths(self) -> List[str]:
        """Load image paths from split-specific directory structure."""
        image_paths = []
        
        # Look for common image extensions
        extensions = ['.jpg', '.jpeg', '.png', '.JPEG', '.JPG', '.PNG', '.bmp', '.BMP']
        
        # Construct path to split directory
        split_dir = os.path.join(self.root_dir, self.split)
        
        if not os.path.exists(split_dir):
            raise FileNotFoundError(f"Split directory not found: {split_dir}")
        
        if os.path.isdir(split_dir):
            # Walk through split directory structure
            for root, dirs, files in os.walk(split_dir):
                for file in files:
                    if any(file.endswith(ext) for ext in extensions):
                        image_paths.append(os.path.join(root, file))
        
        # Sort for reproducibility
        image_paths.sort()
        
        if len(image_paths) == 0:
            raise ValueError(f"No images found in {split_dir}")
        
        print(f"Found {len(image_paths)} images in {split_dir}")
        return image_paths
    
    def _validate_dataset_size(self):
        """Validate dataset size."""
        actual_size = len(self.image_paths)
    
        if actual_size == 0:
            raise ValueError(f"No images found in {self.split} split")
    
        print(f"{self.split} set: {actual_size} images loaded")
    
    # Warn if dataset is very small
        if actual_size < 100:
            print(f"Warning: {self.split} set has only {actual_size} images, consider adding more for better training")
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get cover and secret image pair.
        
        Args:
            idx: Index
            
        Returns:
            Tuple of (cover_image, secret_images)
        """
        # Load cover image
        cover_path = self.image_paths[idx]
        cover_image = self._load_image(cover_path)
        
        # Load secret image(s) - randomly sample different images
        secret_images = []
        for _ in range(self.num_secret_images):
            # Ensure secret image is different from cover image
            secret_idx = idx
            while secret_idx == idx:
                secret_idx = random.randint(0, len(self.image_paths) - 1)
            
            secret_path = self.image_paths[secret_idx]
            secret_image = self._load_image(secret_path)
            secret_images.append(secret_image)
        
        # Return single tensor if only one secret image, list otherwise
        if self.num_secret_images == 1:
            return cover_image, secret_images[0]
        else:
            return cover_image, secret_images
    
    def _load_image(self, path: str) -> torch.Tensor:
        """Load and preprocess single image."""
        try:
            image = Image.open(path).convert('RGB')
            return self.transform(image)
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            # Return random image as fallback
            return torch.rand(3, self.img_size, self.img_size)


class SyntheticSteganographyDataset(data.Dataset):
    """
    Synthetic dataset for testing when ImageNet is not available.
    Generates random images for cover and secret pairs.
    """
    
    def __init__(self, size: int, img_size: int = 144, num_secret_images: int = 1):
        """
        Initialize synthetic dataset.
        
        Args:
            size: Dataset size
            img_size: Image size
            num_secret_images: Number of secret images
        """
        self.size = size
        self.img_size = img_size
        self.num_secret_images = num_secret_images
    
    def __len__(self) -> int:
        return self.size
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate random cover and secret images."""
        # Generate cover image
        cover_image = torch.rand(3, self.img_size, self.img_size)
        
        # Generate secret image(s)
        secret_images = []
        for _ in range(self.num_secret_images):
            secret_image = torch.rand(3, self.img_size, self.img_size)
            secret_images.append(secret_image)
        
        if self.num_secret_images == 1:
            return cover_image, secret_images[0]
        else:
            return cover_image, secret_images

def create_data_loaders(data_dir: str, batch_size: int = 8, img_size: int = 144,
                       num_secret_images: int = 1, num_workers: int = 4,
                       use_synthetic: bool = False) -> Tuple[data.DataLoader, data.DataLoader, data.DataLoader]:
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        data_dir: Directory containing dataset folder with train/val/test subdirs
        batch_size: Batch size
        img_size: Image size
        num_secret_images: Number of secret images to hide
        num_workers: Number of worker processes
        use_synthetic: Use synthetic data if real dataset not available
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    
    # Check if the dataset directory structure exists
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')
    
    dataset_exists = (os.path.exists(train_dir) and 
                     os.path.exists(val_dir) and 
                     os.path.exists(test_dir))
    
    if use_synthetic or not dataset_exists:
        if not dataset_exists:
            print(f"Dataset directory structure not found at {data_dir}")
            print("Expected structure: dataset/train, dataset/val, dataset/test")
        print("Using synthetic dataset...")
        
        # Create synthetic datasets
        train_dataset = SyntheticSteganographyDataset(45000, img_size, num_secret_images)
        val_dataset = SyntheticSteganographyDataset(5000, img_size, num_secret_images)
        test_dataset = SyntheticSteganographyDataset(5000, img_size, num_secret_images)
    else:
        print(f"Using real dataset from {data_dir}...")
        
        # Create transforms for training (with augmentation)
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            transforms.ToTensor(),
        ])
        
        # Create transforms for validation/test (no augmentation)
        val_test_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        
        try:
            # Create datasets for each split
            train_dataset = ImageNetSteganographyDataset(
                data_dir, 'train', img_size, num_secret_images, train_transform
            )
            val_dataset = ImageNetSteganographyDataset(
                data_dir, 'val', img_size, num_secret_images, val_test_transform
            )
            test_dataset = ImageNetSteganographyDataset(
                data_dir, 'test', img_size, num_secret_images, val_test_transform
            )
        except (FileNotFoundError, ValueError) as e:
            print(f"Error loading dataset: {e}")
            print("Falling back to synthetic dataset...")
            
            # Fallback to synthetic data
            train_dataset = SyntheticSteganographyDataset(45000, img_size, num_secret_images)
            val_dataset = SyntheticSteganographyDataset(5000, img_size, num_secret_images)
            test_dataset = SyntheticSteganographyDataset(5000, img_size, num_secret_images)
    
    # Determine collate function based on number of secret images
    collate_fn = collate_fn_multiple_secrets if num_secret_images > 1 else None
    
    # Create data loaders
    train_loader = data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True, drop_last=True,
        collate_fn=collate_fn
    )
    
    val_loader = data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        collate_fn=collate_fn
    )
    
    test_loader = data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader, test_loader

def collate_fn_multiple_secrets(batch):
    """
    Custom collate function for handling multiple secret images.
    """
    cover_images = []
    secret_images_list = [[] for _ in range(len(batch[0][1]))]  # Assuming all have same number of secrets
    
    for cover, secrets in batch:
        cover_images.append(cover)
        if isinstance(secrets, list):
            for i, secret in enumerate(secrets):
                secret_images_list[i].append(secret)
        else:
            secret_images_list[0].append(secrets)
    
    cover_batch = torch.stack(cover_images)
    
    if len(secret_images_list) == 1:
        secret_batch = torch.stack(secret_images_list[0])
        return cover_batch, secret_batch
    else:
        secret_batches = [torch.stack(secrets) for secrets in secret_images_list]
        return cover_batch, secret_batches


class ImageQualityMetrics:
    """
    Calculate image quality metrics as mentioned in the paper.
    """
    
    @staticmethod
    def psnr(img1: torch.Tensor, img2: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
        """
        Calculate Peak Signal-to-Noise Ratio (PSNR).
        
        Args:
            img1: First image tensor
            img2: Second image tensor  
            max_val: Maximum possible pixel value
            
        Returns:
            PSNR value
        """
        mse = torch.mean((img1 - img2) ** 2)
        if mse == 0:
            return torch.tensor(float('inf'))
        return 20 * torch.log10(max_val / torch.sqrt(mse))
    
    @staticmethod
    def ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11, 
             k1: float = 0.01, k2: float = 0.03, L: float = 1.0) -> torch.Tensor:
        """
        Calculate Structural Similarity Index (SSIM).
        
        Args:
            img1: First image tensor (B, C, H, W)
            img2: Second image tensor (B, C, H, W)
            window_size: Window size for local statistics
            k1, k2: Constants for stability
            L: Dynamic range of pixel values
            
        Returns:
            SSIM value
        """
        # Convert to grayscale if needed
        if img1.shape[1] == 3:
            img1 = 0.299 * img1[:, 0] + 0.587 * img1[:, 1] + 0.114 * img1[:, 2]
            img1 = img1.unsqueeze(1)
        if img2.shape[1] == 3:
            img2 = 0.299 * img2[:, 0] + 0.587 * img2[:, 1] + 0.114 * img2[:, 2]
            img2 = img2.unsqueeze(1)
        
        # Calculate means
        mu1 = torch.mean(img1)
        mu2 = torch.mean(img2)
        
        # Calculate variances and covariance
        sigma1_sq = torch.var(img1)
        sigma2_sq = torch.var(img2)
        sigma12 = torch.mean((img1 - mu1) * (img2 - mu2))
        
        # SSIM constants
        c1 = (k1 * L) ** 2
        c2 = (k2 * L) ** 2
        
        # Calculate SSIM
        numerator = (2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)
        denominator = (mu1 ** 2 + mu2 ** 2 + c1) * (sigma1_sq + sigma2_sq + c2)
        
        return numerator / denominator


if __name__ == "__main__":
    # Test dataset functionality
    print("Testing TRPSteg Dataset...")
    
    # Test with synthetic data
    print("\n--- Testing Synthetic Dataset ---")
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir="", batch_size=4, use_synthetic=True, num_secret_images=1
    )
    
    # Test single secret image
    for cover, secret in train_loader:
        print(f"Cover batch shape: {cover.shape}")
        print(f"Secret batch shape: {secret.shape}")
        break
    
    # Test multiple secret images
    print("\n--- Testing Multiple Secret Images ---")
    train_loader_multi, _, _ = create_data_loaders(
        data_dir="", batch_size=4, use_synthetic=True, num_secret_images=2
    )
    
    for cover, secrets in train_loader_multi:
        print(f"Cover batch shape: {cover.shape}")
        print(f"Number of secret batches: {len(secrets)}")
        print(f"Secret batch shapes: {[s.shape for s in secrets]}")
        break
    
    # Test image quality metrics
    print("\n--- Testing Image Quality Metrics ---")
    img1 = torch.rand(2, 3, 144, 144)
    img2 = img1 + 0.1 * torch.randn_like(img1)  # Add some noise
    
    metrics = ImageQualityMetrics()
    psnr_val = metrics.psnr(img1, img2)
    ssim_val = metrics.ssim(img1, img2)
    
    print(f"PSNR: {psnr_val:.2f} dB")
    print(f"SSIM: {ssim_val:.4f}")
    
    print("\n✓ Dataset tests passed!")
