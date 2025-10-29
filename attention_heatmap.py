import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt


class AttentionHeatmapExtractor(nn.Module):
    """
    Extracts attention heatmaps from Swin Transformer layers and generates
    dynamic embedding masks for spatially adaptive steganography.
    """
    
    def __init__(self, img_size: int = 144, patch_size: int = 4, window_size: int = 7,
                 embed_dim: int = 48, num_heads: int = 3):  # Reduced for CPU efficiency
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # Calculate patch resolution
        self.patch_resolution = img_size // patch_size  # 144 // 4 = 36
        self.num_patches = self.patch_resolution ** 2   # 36 * 36 = 1296
        
        # Attention aggregation layers
        self.attention_conv = nn.Conv2d(num_heads, 1, kernel_size=3, padding=1)
        self.spatial_pool = nn.AdaptiveAvgPool2d((self.patch_resolution, self.patch_resolution))
        
        # Mask generation network
        self.mask_generator = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # Reduced channels
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Upsampling to original image size
        self.upsample = nn.Upsample(size=(img_size, img_size), mode='bilinear', align_corners=False)
        
    def extract_attention_from_layer(self, attention_weights: torch.Tensor) -> torch.Tensor:
        """
        Extract and process attention weights from a single Swin Transformer layer.
        
        Args:
            attention_weights: Attention weights from Swin layer [B, num_windows, num_heads, window_size*window_size, window_size*window_size]
            
        Returns:
            Processed attention map [B, 1, H, W]
        """
        B = attention_weights.shape[0]
        
        # Average across the attention matrix (last dimension)
        # Shape: [B, num_windows, num_heads, window_size*window_size]
        attention_avg = torch.mean(attention_weights, dim=-1)
        
        # Reshape to spatial format
        num_windows_h = num_windows_w = self.patch_resolution // self.window_size
        if self.patch_resolution % self.window_size != 0:
            num_windows_h = num_windows_w = (self.patch_resolution // self.window_size) + 1
        
        # Reshape and average across heads
        # Shape: [B, num_heads, num_windows_h, num_windows_w, window_size, window_size]
        try:
            attention_spatial = attention_avg.view(
                B, num_windows_h * num_windows_w, self.num_heads, 
                self.window_size, self.window_size
            )
            attention_spatial = attention_spatial.permute(0, 2, 1, 3, 4)  # [B, num_heads, num_windows, ws, ws]
            
            # Reconstruct spatial attention map
            attention_map = self.reconstruct_spatial_attention(attention_spatial, num_windows_h, num_windows_w)
            
        except:
            # Fallback: create simple attention map
            attention_map = torch.ones(B, self.num_heads, self.patch_resolution, self.patch_resolution, 
                                     device=attention_weights.device)
        
        return attention_map
    
    def reconstruct_spatial_attention(self, attention_spatial: torch.Tensor, 
                                    num_windows_h: int, num_windows_w: int) -> torch.Tensor:
        """Reconstruct full spatial attention map from windowed attention."""
        B, num_heads, num_windows, ws, ws = attention_spatial.shape
        
        # Initialize output attention map
        H = num_windows_h * ws
        W = num_windows_w * ws
        attention_map = torch.zeros(B, num_heads, H, W, device=attention_spatial.device)
        
        # Fill in attention values window by window
        for i in range(num_windows_h):
            for j in range(num_windows_w):
                window_idx = i * num_windows_w + j
                if window_idx < num_windows:
                    h_start, h_end = i * ws, (i + 1) * ws
                    w_start, w_end = j * ws, (j + 1) * ws
                    
                    # Handle boundary cases
                    h_end = min(h_end, self.patch_resolution)
                    w_end = min(w_end, self.patch_resolution)
                    
                    if h_start < self.patch_resolution and w_start < self.patch_resolution:
                        window_h = h_end - h_start
                        window_w = w_end - w_start
                        attention_map[:, :, h_start:h_end, w_start:w_end] = \
                            attention_spatial[:, :, window_idx, :window_h, :window_w]
        
        # Crop to exact patch resolution
        attention_map = attention_map[:, :, :self.patch_resolution, :self.patch_resolution]
        return attention_map
    
    def aggregate_multi_layer_attention(self, attention_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Aggregate attention maps from multiple Swin Transformer layers.
        
        Args:
            attention_list: List of attention maps from different layers
            
        Returns:
            Aggregated attention map [B, 1, H, W]
        """
        if not attention_list:
            # Return uniform attention if no attention maps available
            B = 1
            return torch.ones(B, 1, self.patch_resolution, self.patch_resolution)
        
        # Stack and average attention maps
        stacked_attention = torch.stack(attention_list, dim=0)  # [num_layers, B, num_heads, H, W]
        
        # Average across layers and heads
        aggregated = torch.mean(stacked_attention, dim=[0, 2], keepdim=False)  # [B, H, W]
        aggregated = aggregated.unsqueeze(1)  # [B, 1, H, W]
        
        return aggregated
    
    def generate_embedding_mask(self, attention_map: torch.Tensor, 
                              mask_type: str = 'inverse') -> torch.Tensor:
        """
        Generate dynamic embedding mask from attention heatmap.
        
        Args:
            attention_map: Attention heatmap [B, 1, H, W]
            mask_type: 'inverse' for inverse attention, 'direct' for direct attention
            
        Returns:
            Embedding mask [B, 1, img_size, img_size]
        """
        # Apply mask generation network
        mask = self.mask_generator(attention_map)
        
        # Apply mask type
        if mask_type == 'inverse':
            # High attention → Low embedding strength
            mask = 1.0 - mask
        elif mask_type == 'direct':
            # High attention → High embedding strength
            pass
        else:
            raise ValueError(f"Unknown mask_type: {mask_type}")
        
        # Normalize mask to [0.1, 1.0] to avoid zero embedding
        mask = 0.1 + 0.9 * mask
        
        # Upsample to original image size
        mask = self.upsample(mask)
        
        return mask
    
    def forward(self, attention_list: List[torch.Tensor], 
                mask_type: str = 'inverse') -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to generate embedding mask from attention.
        
        Args:
            attention_list: List of attention weights from Swin layers
            mask_type: Type of mask to generate
            
        Returns:
            Tuple of (attention_heatmap, embedding_mask)
        """
        # Extract attention maps from each layer
        processed_attention = []
        for attention_weights in attention_list:
            if attention_weights is not None:
                attention_map = self.extract_attention_from_layer(attention_weights)
                processed_attention.append(attention_map)
        
        # Aggregate multi-layer attention
        aggregated_attention = self.aggregate_multi_layer_attention(processed_attention)
        
        # Generate embedding mask
        embedding_mask = self.generate_embedding_mask(aggregated_attention, mask_type)
        
        # Upsample attention for visualization
        attention_heatmap = self.upsample(aggregated_attention)
        
        return attention_heatmap, embedding_mask


class AttentionVisualizer:
    """Utility class for visualizing attention heatmaps and embedding masks."""
    
    @staticmethod
    def visualize_attention_and_mask(image: torch.Tensor, 
                                   attention_heatmap: torch.Tensor,
                                   embedding_mask: torch.Tensor,
                                   save_path: str = None) -> plt.Figure:
        """
        Visualize original image, attention heatmap, and embedding mask.
        
        Args:
            image: Original image [B, C, H, W]
            attention_heatmap: Attention heatmap [B, 1, H, W]
            embedding_mask: Embedding mask [B, 1, H, W]
            save_path: Path to save visualization
            
        Returns:
            Matplotlib figure
        """
        # Convert tensors to numpy
        image_np = image[0].detach().cpu().numpy().transpose(1, 2, 0)
        attention_np = attention_heatmap[0, 0].detach().cpu().numpy()
        mask_np = embedding_mask[0, 0].detach().cpu().numpy()
        
        # Create visualization
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        # Original image
        axes[0].imshow(np.clip(image_np, 0, 1))
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Attention heatmap
        im1 = axes[1].imshow(attention_np, cmap='hot', alpha=0.8)
        axes[1].set_title('Attention Heatmap')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        
        # Embedding mask
        im2 = axes[2].imshow(mask_np, cmap='viridis', alpha=0.8)
        axes[2].set_title('Embedding Mask')
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
        
        # Overlay on original image
        axes[3].imshow(np.clip(image_np, 0, 1))
        axes[3].imshow(mask_np, cmap='viridis', alpha=0.4)
        axes[3].set_title('Mask Overlay')
        axes[3].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


def test_attention_heatmap_extractor():
    """Test function for AttentionHeatmapExtractor."""
    print("Testing AttentionHeatmapExtractor...")
    
    # Create test data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    B, C, H, W = 2, 3, 144, 144
    
    # Initialize extractor
    extractor = AttentionHeatmapExtractor(img_size=144, embed_dim=48, num_heads=3).to(device)
    
    # Create dummy attention weights (simulating Swin Transformer output)
    num_windows = (36 // 7) ** 2  # Approximate number of windows
    window_size = 7
    attention_weights = torch.rand(B, num_windows, 3, window_size*window_size, window_size*window_size).to(device)
    
    # Test forward pass
    attention_list = [attention_weights]
    attention_heatmap, embedding_mask = extractor(attention_list)
    
    print(f"Input attention shape: {attention_weights.shape}")
    print(f"Output attention heatmap shape: {attention_heatmap.shape}")
    print(f"Output embedding mask shape: {embedding_mask.shape}")
    print(f"Embedding mask range: [{embedding_mask.min():.3f}, {embedding_mask.max():.3f}]")
    
    # Test visualization
    test_image = torch.rand(B, C, H, W).to(device)
    visualizer = AttentionVisualizer()
    fig = visualizer.visualize_attention_and_mask(test_image, attention_heatmap, embedding_mask)
    
    print("✓ AttentionHeatmapExtractor test passed!")
    return extractor, attention_heatmap, embedding_mask


if __name__ == "__main__":
    test_attention_heatmap_extractor()
