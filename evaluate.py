import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import argparse
import json
from tqdm import tqdm
from typing import Dict, List, Tuple
import cv2

from trpsteg_model import create_trpsteg_model, TRPStegLoss
from dataset import create_data_loaders, ImageQualityMetrics
from recursive_permutation import RecursivePermutation


class TRPStegEvaluator:
    """
    Evaluator for TRPSteg model following paper evaluation methodology.
    """
    
    def __init__(self, config: Dict, model_path: str):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = create_trpsteg_model(config).to(self.device)
        self.load_model(model_path)
        
        # Initialize metrics
        self.metrics = ImageQualityMetrics()
        
        # Load test data
        _, _, self.test_loader = create_data_loaders(
            data_dir=config['data_dir'],
            batch_size=config.get('eval_batch_size', 1),
            img_size=config['img_size'],
            num_secret_images=config.get('num_secret_images', 1),
            num_workers=config.get('num_workers', 4),
            use_synthetic=config.get('use_synthetic', False)
        )
        
        print(f"Initialized TRPSteg Evaluator")
        print(f"Model: {config['model_type']}")
        print(f"Device: {self.device}")
    
    def load_model(self, model_path: str):
        """Load trained model."""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"Loaded model from {model_path}")
    
    def calculate_embedding_capacity(self) -> float:
        """
        Calculate embedding capacity (EC) as defined in the paper.
        EC = NS / NC where NS is number of concealed bits, NC is number of pixels in cover.
        """
        img_size = self.config['img_size']
        num_secret_images = self.config.get('num_secret_images', 1)
        
        # Number of concealed bits (secret images)
        NS = num_secret_images * img_size * img_size * 3 * 8  # 3 channels, 8 bits per pixel
        
        # Number of pixels in cover image
        NC = img_size * img_size
        
        # Embedding capacity in bits per pixel (bpp)
        EC = NS / NC
        
        return EC
    
    def evaluate_model(self) -> Dict[str, float]:
        """
        Comprehensive evaluation of the model.
        """
        print("Starting model evaluation...")
        
        total_psnr_cover = 0.0
        total_psnr_secret = 0.0
        total_ssim_cover = 0.0
        total_ssim_secret = 0.0
        total_mse_cover = 0.0
        total_mse_secret = 0.0
        num_samples = 0
        
        # Store some examples for visualization
        examples = []
        
        with torch.no_grad():
            for batch_idx, (cover_images, secret_images) in enumerate(tqdm(self.test_loader, desc='Evaluating')):
                cover_images = cover_images.to(self.device)
                
                if isinstance(secret_images, list):
                    secret_images = [s.to(self.device) for s in secret_images]
                else:
                    secret_images = secret_images.to(self.device)
                
                # Forward pass
                container_images, extracted_secrets = self.model(cover_images, secret_images)
                
                # Calculate metrics for cover vs container
                psnr_cover = self.metrics.psnr(cover_images, container_images).item()
                ssim_cover = self.metrics.ssim(cover_images, container_images).item()
                mse_cover = torch.mean((cover_images - container_images) ** 2).item()
                
                # Calculate metrics for secret vs extracted
                if isinstance(secret_images, list):
                    psnr_secret = sum(self.metrics.psnr(s, e).item() 
                                    for s, e in zip(secret_images, extracted_secrets)) / len(secret_images)
                    ssim_secret = sum(self.metrics.ssim(s, e).item() 
                                    for s, e in zip(secret_images, extracted_secrets)) / len(secret_images)
                    mse_secret = sum(torch.mean((s - e) ** 2).item() 
                                   for s, e in zip(secret_images, extracted_secrets)) / len(secret_images)
                else:
                    psnr_secret = self.metrics.psnr(secret_images, extracted_secrets).item()
                    ssim_secret = self.metrics.ssim(secret_images, extracted_secrets).item()
                    mse_secret = torch.mean((secret_images - extracted_secrets) ** 2).item()
                
                # Accumulate metrics
                batch_size = cover_images.size(0)
                total_psnr_cover += psnr_cover * batch_size
                total_psnr_secret += psnr_secret * batch_size
                total_ssim_cover += ssim_cover * batch_size
                total_ssim_secret += ssim_secret * batch_size
                total_mse_cover += mse_cover * batch_size
                total_mse_secret += mse_secret * batch_size
                num_samples += batch_size
                
                # Store first few examples for visualization
                if len(examples) < 5:
                    examples.append({
                        'cover': cover_images[0].cpu(),
                        'container': container_images[0].cpu(),
                        'secret': secret_images[0].cpu() if not isinstance(secret_images, list) else secret_images[0][0].cpu(),
                        'extracted': extracted_secrets[0].cpu() if not isinstance(extracted_secrets, list) else extracted_secrets[0][0].cpu(),
                        'psnr_cover': psnr_cover,
                        'psnr_secret': psnr_secret,
                        'ssim_cover': ssim_cover,
                        'ssim_secret': ssim_secret
                    })
        
        # Calculate average metrics
        results = {
            'psnr_cover': total_psnr_cover / num_samples,
            'psnr_secret': total_psnr_secret / num_samples,
            'ssim_cover': total_ssim_cover / num_samples,
            'ssim_secret': total_ssim_secret / num_samples,
            'mse_cover': total_mse_cover / num_samples,
            'mse_secret': total_mse_secret / num_samples,
            'embedding_capacity': self.calculate_embedding_capacity(),
            'num_samples': num_samples
        }
        
        return results, examples
    
    def analyze_residual_images(self, examples: List[Dict]) -> Dict[str, np.ndarray]:
        """
        Analyze residual images between cover and container as mentioned in the paper.
        """
        residual_analysis = {}
        
        for i, example in enumerate(examples[:3]):  # Analyze first 3 examples
            cover = example['cover'].numpy().transpose(1, 2, 0)
            container = example['container'].numpy().transpose(1, 2, 0)
            
            # Calculate residual image
            residual = np.abs(cover - container)
            
            # Enhance residual by multiplying by 50 (as mentioned in paper)
            residual_enhanced = np.clip(residual * 50, 0, 1)
            
            residual_analysis[f'example_{i}'] = {
                'cover': cover,
                'container': container,
                'residual': residual,
                'residual_enhanced': residual_enhanced
            }
        
        return residual_analysis
    
    def calculate_histogram_analysis(self, examples: List[Dict]) -> Dict[str, np.ndarray]:
        """
        Calculate histogram analysis as mentioned in the paper.
        """
        histogram_analysis = {}
        
        for i, example in enumerate(examples[:3]):
            cover = example['cover'].numpy()
            container = example['container'].numpy()
            secret = example['secret'].numpy()
            extracted = example['extracted'].numpy()
            
            # Calculate histograms for each channel
            channels = ['red', 'green', 'blue']
            for ch_idx, channel in enumerate(channels):
                cover_hist, bins = np.histogram(cover[ch_idx].flatten(), bins=256, range=(0, 1))
                container_hist, _ = np.histogram(container[ch_idx].flatten(), bins=256, range=(0, 1))
                secret_hist, _ = np.histogram(secret[ch_idx].flatten(), bins=256, range=(0, 1))
                extracted_hist, _ = np.histogram(extracted[ch_idx].flatten(), bins=256, range=(0, 1))
                
                histogram_analysis[f'example_{i}_{channel}'] = {
                    'cover': cover_hist,
                    'container': container_hist,
                    'secret': secret_hist,
                    'extracted': extracted_hist,
                    'bins': bins[:-1]
                }
        
        return histogram_analysis
    
    def calculate_entropy(self, image: np.ndarray) -> Tuple[float, float, float]:
        """
        Calculate entropy for each channel as mentioned in the paper.
        """
        entropies = []
        
        for ch in range(3):  # RGB channels
            channel_data = (image[ch] * 255).astype(np.uint8)
            hist, _ = np.histogram(channel_data, bins=256, range=(0, 256))
            hist = hist / hist.sum()  # Normalize
            
            # Calculate entropy
            entropy = -np.sum(hist * np.log2(hist + 1e-10))  # Add small value to avoid log(0)
            entropies.append(entropy)
        
        return tuple(entropies)
    
    def generate_evaluation_report(self, results: Dict[str, float], examples: List[Dict], 
                                 output_dir: str = './evaluation_results'):
        """
        Generate comprehensive evaluation report with visualizations.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Print results
        print("\n" + "="*80)
        print("TRPSteg Evaluation Results")
        print("="*80)
        print(f"Model Type: {self.config['model_type']}")
        print(f"Image Size: {self.config['img_size']}x{self.config['img_size']}")
        print(f"Number of Secret Images: {self.config.get('num_secret_images', 1)}")
        print(f"Test Samples: {results['num_samples']}")
        print("-"*80)
        print("Image Quality Metrics:")
        print(f"  Cover Image PSNR: {results['psnr_cover']:.2f} dB")
        print(f"  Secret Image PSNR: {results['psnr_secret']:.2f} dB")
        print(f"  Cover Image SSIM: {results['ssim_cover']:.4f}")
        print(f"  Secret Image SSIM: {results['ssim_secret']:.4f}")
        print(f"  Cover Image MSE: {results['mse_cover']:.6f}")
        print(f"  Secret Image MSE: {results['mse_secret']:.6f}")
        print("-"*80)
        print(f"Embedding Capacity: {results['embedding_capacity']:.1f} bpp")
        print("="*80)
        
        # Save results to JSON
        with open(os.path.join(output_dir, 'evaluation_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        # Generate visualizations
        self.create_visual_comparison(examples, output_dir)
        self.create_residual_analysis(examples, output_dir)
        self.create_histogram_analysis(examples, output_dir)
        
        print(f"Evaluation report saved to {output_dir}")
    
    def create_visual_comparison(self, examples: List[Dict], output_dir: str):
        """Create visual comparison of images."""
        for i, example in enumerate(examples[:3]):
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # Convert tensors to numpy and transpose for matplotlib
            cover = example['cover'].numpy().transpose(1, 2, 0)
            container = example['container'].numpy().transpose(1, 2, 0)
            secret = example['secret'].numpy().transpose(1, 2, 0)
            extracted = example['extracted'].numpy().transpose(1, 2, 0)
            
            # Calculate entropy for each image
            cover_entropy = self.calculate_entropy(example['cover'].numpy())
            container_entropy = self.calculate_entropy(example['container'].numpy())
            secret_entropy = self.calculate_entropy(example['secret'].numpy())
            extracted_entropy = self.calculate_entropy(example['extracted'].numpy())
            
            axes[0, 0].imshow(np.clip(cover, 0, 1))
            axes[0, 0].set_title(f'Cover Image\nR:{cover_entropy[0]:.3f} G:{cover_entropy[1]:.3f} B:{cover_entropy[2]:.3f}')
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(np.clip(container, 0, 1))
            axes[0, 1].set_title(f'Container Image\nR:{container_entropy[0]:.3f} G:{container_entropy[1]:.3f} B:{container_entropy[2]:.3f}')
            axes[0, 1].axis('off')
            
            axes[1, 0].imshow(np.clip(secret, 0, 1))
            axes[1, 0].set_title(f'Secret Image\nR:{secret_entropy[0]:.3f} G:{secret_entropy[1]:.3f} B:{secret_entropy[2]:.3f}')
            axes[1, 0].axis('off')
            
            axes[1, 1].imshow(np.clip(extracted, 0, 1))
            axes[1, 1].set_title(f'Extracted Secret\nR:{extracted_entropy[0]:.3f} G:{extracted_entropy[1]:.3f} B:{extracted_entropy[2]:.3f}')
            axes[1, 1].axis('off')
            
            plt.suptitle(f'Example {i+1} - PSNR(C/S): {example["psnr_cover"]:.2f}/{example["psnr_secret"]:.2f} dB')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'visual_comparison_{i+1}.png'), dpi=300, bbox_inches='tight')
            plt.close()
    
    def create_residual_analysis(self, examples: List[Dict], output_dir: str):
        """Create residual analysis visualization."""
        residual_analysis = self.analyze_residual_images(examples)
        
        for key, data in residual_analysis.items():
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            axes[0, 0].imshow(np.clip(data['cover'], 0, 1))
            axes[0, 0].set_title('Cover Image')
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(np.clip(data['container'], 0, 1))
            axes[0, 1].set_title('Container Image')
            axes[0, 1].axis('off')
            
            axes[1, 0].imshow(np.clip(data['residual'], 0, 1))
            axes[1, 0].set_title('Residual Image')
            axes[1, 0].axis('off')
            
            axes[1, 1].imshow(np.clip(data['residual_enhanced'], 0, 1))
            axes[1, 1].set_title('Residual Image (×50)')
            axes[1, 1].axis('off')
            
            plt.suptitle(f'Residual Analysis - {key}')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'residual_analysis_{key}.png'), dpi=300, bbox_inches='tight')
            plt.close()
    
    def create_histogram_analysis(self, examples: List[Dict], output_dir: str):
        """Create histogram analysis visualization."""
        histogram_analysis = self.calculate_histogram_analysis(examples)
        
        # Group by example
        for i in range(3):
            fig, axes = plt.subplots(3, 4, figsize=(16, 12))
            
            channels = ['red', 'green', 'blue']
            colors = ['red', 'green', 'blue']
            
            for ch_idx, (channel, color) in enumerate(zip(channels, colors)):
                key = f'example_{i}_{channel}'
                if key in histogram_analysis:
                    data = histogram_analysis[key]
                    
                    axes[ch_idx, 0].plot(data['bins'], data['cover'], color=color, alpha=0.7)
                    axes[ch_idx, 0].set_title(f'Cover - {channel.capitalize()}')
                    axes[ch_idx, 0].set_xlim(0, 1)
                    
                    axes[ch_idx, 1].plot(data['bins'], data['container'], color=color, alpha=0.7)
                    axes[ch_idx, 1].set_title(f'Container - {channel.capitalize()}')
                    axes[ch_idx, 1].set_xlim(0, 1)
                    
                    axes[ch_idx, 2].plot(data['bins'], data['secret'], color=color, alpha=0.7)
                    axes[ch_idx, 2].set_title(f'Secret - {channel.capitalize()}')
                    axes[ch_idx, 2].set_xlim(0, 1)
                    
                    axes[ch_idx, 3].plot(data['bins'], data['extracted'], color=color, alpha=0.7)
                    axes[ch_idx, 3].set_title(f'Extracted - {channel.capitalize()}')
                    axes[ch_idx, 3].set_xlim(0, 1)
            
            plt.suptitle(f'Histogram Analysis - Example {i+1}')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'histogram_analysis_example_{i+1}.png'), dpi=300, bbox_inches='tight')
            plt.close()


def main():
    parser = argparse.ArgumentParser(description='Evaluate TRPSteg Model')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--config', type=str, default='config.json', help='Path to config file')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results', help='Output directory for results')
    
    args = parser.parse_args()
    
    # Load configuration
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        raise FileNotFoundError(f"Config file not found: {args.config}")
    
    # Override evaluation settings
    config['eval_batch_size'] = 1  # Use batch size 1 for detailed analysis
    
    # Initialize evaluator
    evaluator = TRPStegEvaluator(config, args.model_path)
    
    # Run evaluation
    results, examples = evaluator.evaluate_model()
    
    # Generate report
    evaluator.generate_evaluation_report(results, examples, args.output_dir)


if __name__ == '__main__':
    main()
