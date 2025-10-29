import os
import torch
import numpy as np
from PIL import Image
import argparse
import json
import matplotlib.pyplot as plt
from torchvision import transforms

from trpsteg_model import create_trpsteg_model
from dataset import ImageQualityMetrics
from recursive_permutation import RecursivePermutation


class TRPStegDemo:
    """
    Demo class for TRPSteg model to hide and extract secret images.
    """
    
    def __init__(self, model_path: str, config_path: str = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load configuration
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        else:
            # Default config for demo
            self.config = {
                'model_type': 'TRPSteg_H1',
                'img_size': 144,
                'num_secret_images': 1
            }
        
        # Load model
        self.model = create_trpsteg_model(self.config).to(self.device)
        self.load_model(model_path)
        
        # Initialize metrics
        self.metrics = ImageQualityMetrics()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((self.config['img_size'], self.config['img_size'])),
            transforms.ToTensor()
        ])
        
        # Image postprocessing
        self.to_pil = transforms.ToPILImage()
        
        print(f"TRPSteg Demo initialized")
        print(f"Model: {self.config['model_type']}")
        print(f"Image size: {self.config['img_size']}x{self.config['img_size']}")
        print(f"Device: {self.device}")
    
    def load_model(self, model_path: str):
        """Load trained model."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"Loaded model from {model_path}")
    
    def load_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess image."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        return image_tensor
    
    def save_image(self, image_tensor: torch.Tensor, output_path: str):
        """Save tensor as image."""
        # Ensure tensor is on CPU and in correct format
        if image_tensor.dim() == 4:
            image_tensor = image_tensor.squeeze(0)
        
        image_tensor = torch.clamp(image_tensor, 0, 1)
        image = self.to_pil(image_tensor.cpu())
        image.save(output_path)
        print(f"Image saved to {output_path}")
    
    def hide_secret(self, cover_path: str, secret_paths: list, output_dir: str = './demo_output') -> dict:
        """
        Hide secret image(s) in cover image.
        
        Args:
            cover_path: Path to cover image
            secret_paths: List of paths to secret images
            output_dir: Output directory for results
            
        Returns:
            Dictionary with results and metrics
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Load cover image
        cover_image = self.load_image(cover_path)
        
        # Load secret images
        secret_images = []
        for secret_path in secret_paths:
            secret_image = self.load_image(secret_path)
            secret_images.append(secret_image)
        
        # Prepare secret images for model
        if len(secret_images) == 1:
            secret_input = secret_images[0]
        else:
            secret_input = secret_images
        
        # Hide secret in cover
        with torch.no_grad():
            container_image = self.model.hide(cover_image, secret_input)
        
        # Calculate metrics
        psnr_cover = self.metrics.psnr(cover_image, container_image).item()
        ssim_cover = self.metrics.ssim(cover_image, container_image).item()
        mse_cover = torch.mean((cover_image - container_image) ** 2).item()
        
        # Save container image
        container_path = os.path.join(output_dir, 'container_image.png')
        self.save_image(container_image, container_path)
        
        # Create comparison visualization
        self.create_hiding_visualization(cover_image, container_image, secret_images, output_dir)
        
        results = {
            'container_path': container_path,
            'psnr_cover': psnr_cover,
            'ssim_cover': ssim_cover,
            'mse_cover': mse_cover,
            'embedding_capacity': self.calculate_embedding_capacity()
        }
        
        print(f"\nHiding Results:")
        print(f"PSNR (Cover vs Container): {psnr_cover:.2f} dB")
        print(f"SSIM (Cover vs Container): {ssim_cover:.4f}")
        print(f"MSE (Cover vs Container): {mse_cover:.6f}")
        print(f"Embedding Capacity: {results['embedding_capacity']:.1f} bpp")
        
        return results
    
    def extract_secret(self, container_path: str, output_dir: str = './demo_output') -> dict:
        """
        Extract secret image(s) from container image.
        
        Args:
            container_path: Path to container image
            output_dir: Output directory for results
            
        Returns:
            Dictionary with results and paths to extracted images
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Load container image
        container_image = self.load_image(container_path)
        
        # Extract secret(s)
        with torch.no_grad():
            extracted_secrets = self.model.extract(container_image)
        
        # Handle single or multiple secrets
        if not isinstance(extracted_secrets, list):
            extracted_secrets = [extracted_secrets]
        
        # Save extracted images
        extracted_paths = []
        for i, secret in enumerate(extracted_secrets):
            secret_path = os.path.join(output_dir, f'extracted_secret_{i+1}.png')
            self.save_image(secret, secret_path)
            extracted_paths.append(secret_path)
        
        results = {
            'extracted_paths': extracted_paths,
            'num_secrets': len(extracted_secrets)
        }
        
        print(f"\nExtraction Results:")
        print(f"Number of extracted secrets: {len(extracted_secrets)}")
        for i, path in enumerate(extracted_paths):
            print(f"Extracted secret {i+1}: {path}")
        
        return results
    
    def hide_and_extract(self, cover_path: str, secret_paths: list, output_dir: str = './demo_output') -> dict:
        """
        Complete pipeline: hide secrets and then extract them.
        
        Args:
            cover_path: Path to cover image
            secret_paths: List of paths to secret images
            output_dir: Output directory for results
            
        Returns:
            Dictionary with complete results and metrics
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Load images
        cover_image = self.load_image(cover_path)
        secret_images = []
        for secret_path in secret_paths:
            secret_image = self.load_image(secret_path)
            secret_images.append(secret_image)
        
        # Prepare secret images for model
        if len(secret_images) == 1:
            secret_input = secret_images[0]
        else:
            secret_input = secret_images
        
        # Complete pipeline
        with torch.no_grad():
            container_image, extracted_secrets = self.model(cover_image, secret_input)
        
        # Handle single or multiple secrets
        if not isinstance(extracted_secrets, list):
            extracted_secrets = [extracted_secrets]
        
        # Calculate metrics
        psnr_cover = self.metrics.psnr(cover_image, container_image).item()
        ssim_cover = self.metrics.ssim(cover_image, container_image).item()
        
        # Calculate secret reconstruction metrics
        psnr_secrets = []
        ssim_secrets = []
        for orig, extracted in zip(secret_images, extracted_secrets):
            psnr_secret = self.metrics.psnr(orig, extracted).item()
            ssim_secret = self.metrics.ssim(orig, extracted).item()
            psnr_secrets.append(psnr_secret)
            ssim_secrets.append(ssim_secret)
        
        avg_psnr_secret = np.mean(psnr_secrets)
        avg_ssim_secret = np.mean(ssim_secrets)
        
        # Save images
        container_path = os.path.join(output_dir, 'container_image.png')
        self.save_image(container_image, container_path)
        
        extracted_paths = []
        for i, secret in enumerate(extracted_secrets):
            secret_path = os.path.join(output_dir, f'extracted_secret_{i+1}.png')
            self.save_image(secret, secret_path)
            extracted_paths.append(secret_path)
        
        # Create comprehensive visualization
        self.create_complete_visualization(
            cover_image, container_image, secret_images, extracted_secrets, output_dir
        )
        
        results = {
            'container_path': container_path,
            'extracted_paths': extracted_paths,
            'psnr_cover': psnr_cover,
            'ssim_cover': ssim_cover,
            'psnr_secrets': psnr_secrets,
            'ssim_secrets': ssim_secrets,
            'avg_psnr_secret': avg_psnr_secret,
            'avg_ssim_secret': avg_ssim_secret,
            'embedding_capacity': self.calculate_embedding_capacity()
        }
        
        print(f"\nComplete Pipeline Results:")
        print(f"PSNR (Cover vs Container): {psnr_cover:.2f} dB")
        print(f"SSIM (Cover vs Container): {ssim_cover:.4f}")
        print(f"Average PSNR (Secrets): {avg_psnr_secret:.2f} dB")
        print(f"Average SSIM (Secrets): {avg_ssim_secret:.4f}")
        print(f"Embedding Capacity: {results['embedding_capacity']:.1f} bpp")
        
        return results
    
    def calculate_embedding_capacity(self) -> float:
        """Calculate embedding capacity in bits per pixel."""
        img_size = self.config['img_size']
        num_secret_images = self.config.get('num_secret_images', 1)
        
        # Number of concealed bits
        NS = num_secret_images * img_size * img_size * 3 * 8
        
        # Number of pixels in cover
        NC = img_size * img_size
        
        return NS / NC
    
    def create_hiding_visualization(self, cover_image: torch.Tensor, container_image: torch.Tensor,
                                  secret_images: list, output_dir: str):
        """Create visualization for hiding process."""
        fig, axes = plt.subplots(1, 2 + len(secret_images), figsize=(4 * (2 + len(secret_images)), 4))
        
        if len(secret_images) == 1:
            axes = [axes] if not isinstance(axes, np.ndarray) else axes
        
        # Cover image
        cover_np = cover_image.squeeze().cpu().numpy().transpose(1, 2, 0)
        axes[0].imshow(np.clip(cover_np, 0, 1))
        axes[0].set_title('Cover Image')
        axes[0].axis('off')
        
        # Container image
        container_np = container_image.squeeze().cpu().numpy().transpose(1, 2, 0)
        axes[1].imshow(np.clip(container_np, 0, 1))
        axes[1].set_title('Container Image')
        axes[1].axis('off')
        
        # Secret images
        for i, secret in enumerate(secret_images):
            secret_np = secret.squeeze().cpu().numpy().transpose(1, 2, 0)
            axes[2 + i].imshow(np.clip(secret_np, 0, 1))
            axes[2 + i].set_title(f'Secret Image {i+1}')
            axes[2 + i].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'hiding_process.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_complete_visualization(self, cover_image: torch.Tensor, container_image: torch.Tensor,
                                    secret_images: list, extracted_secrets: list, output_dir: str):
        """Create comprehensive visualization."""
        num_secrets = len(secret_images)
        fig, axes = plt.subplots(2, 2 + num_secrets, figsize=(4 * (2 + num_secrets), 8))
        
        # Top row: Cover, Container, Secret(s)
        cover_np = cover_image.squeeze().cpu().numpy().transpose(1, 2, 0)
        axes[0, 0].imshow(np.clip(cover_np, 0, 1))
        axes[0, 0].set_title('Cover Image')
        axes[0, 0].axis('off')
        
        container_np = container_image.squeeze().cpu().numpy().transpose(1, 2, 0)
        axes[0, 1].imshow(np.clip(container_np, 0, 1))
        axes[0, 1].set_title('Container Image')
        axes[0, 1].axis('off')
        
        for i, secret in enumerate(secret_images):
            secret_np = secret.squeeze().cpu().numpy().transpose(1, 2, 0)
            axes[0, 2 + i].imshow(np.clip(secret_np, 0, 1))
            axes[0, 2 + i].set_title(f'Secret Image {i+1}')
            axes[0, 2 + i].axis('off')
        
        # Bottom row: Residual, Empty, Extracted Secret(s)
        residual = np.abs(cover_np - container_np) * 50  # Enhanced residual
        axes[1, 0].imshow(np.clip(residual, 0, 1))
        axes[1, 0].set_title('Residual (×50)')
        axes[1, 0].axis('off')
        
        axes[1, 1].axis('off')  # Empty space
        
        for i, extracted in enumerate(extracted_secrets):
            extracted_np = extracted.squeeze().cpu().numpy().transpose(1, 2, 0)
            axes[1, 2 + i].imshow(np.clip(extracted_np, 0, 1))
            axes[1, 2 + i].set_title(f'Extracted Secret {i+1}')
            axes[1, 2 + i].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'complete_process.png'), dpi=300, bbox_inches='tight')
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='TRPSteg Demo - Hide and Extract Secret Images')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--mode', type=str, choices=['hide', 'extract', 'complete'], 
                       default='complete', help='Demo mode')
    parser.add_argument('--cover', type=str, required=True, help='Path to cover image')
    parser.add_argument('--secrets', type=str, nargs='+', help='Path(s) to secret image(s)')
    parser.add_argument('--container', type=str, help='Path to container image (for extract mode)')
    parser.add_argument('--output_dir', type=str, default='./demo_output', help='Output directory')
    
    args = parser.parse_args()
    
    # Initialize demo
    demo = TRPStegDemo(args.model_path, args.config)
    
    # Run demo based on mode
    if args.mode == 'hide':
        if not args.secrets:
            raise ValueError("Secret image paths required for hide mode")
        results = demo.hide_secret(args.cover, args.secrets, args.output_dir)
        
    elif args.mode == 'extract':
        if not args.container:
            raise ValueError("Container image path required for extract mode")
        results = demo.extract_secret(args.container, args.output_dir)
        
    else:  # complete mode
        if not args.secrets:
            raise ValueError("Secret image paths required for complete mode")
        results = demo.hide_and_extract(args.cover, args.secrets, args.output_dir)
    
    # Save results
    results_path = os.path.join(args.output_dir, 'demo_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nDemo completed! Results saved to {args.output_dir}")
    print(f"Results summary saved to {results_path}")


if __name__ == '__main__':
    main()
