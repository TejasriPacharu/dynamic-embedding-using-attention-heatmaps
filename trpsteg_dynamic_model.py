import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
import math

from swin_transformer_enhanced import (
    SwinTransformerEncoderWithAttention, 
    PatchEmbedding, 
    PatchUnembedding
)
from attention_heatmap import AttentionHeatmapExtractor
from recursive_permutation import RecursivePermutation


class DynamicHidingNetwork(nn.Module):
    """
    Enhanced Hiding Network with Dynamic Embedding using Attention Heatmaps.
    CPU/GPU optimized with reduced parameters.
    """
    
    def __init__(self, img_size: int = 144, embed_dim: int = 48, num_secret_images: int = 1,
                 use_encryption: bool = False, depths: List[int] = [2, 2], 
                 num_heads: List[int] = [3, 6], window_size: int = 7):
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.num_secret_images = num_secret_images
        self.use_encryption = use_encryption
        
        # Input channels: cover (3) + secret images (3 * num_secret_images)
        input_channels = 3 + 3 * num_secret_images
        
        # Patch embedding for combined input
        self.patch_embed = PatchEmbedding(
            img_size=img_size, patch_size=4, 
            in_chans=input_channels, embed_dim=embed_dim
        )
        
        # Swin Transformer encoder with attention output
        self.swin_encoder = SwinTransformerEncoderWithAttention(
            img_size=img_size, patch_size=4, in_chans=input_channels,
            embed_dim=embed_dim, depths=depths, num_heads=num_heads,
            window_size=window_size, mlp_ratio=2., drop_path_rate=0.1
        )
        
        # Attention heatmap extractor for dynamic embedding
        self.attention_extractor = AttentionHeatmapExtractor(
            img_size=img_size, patch_size=4, window_size=window_size,
            embed_dim=embed_dim, num_heads=num_heads[0]
        )
        
        # Feature fusion layers with attention guidance
        self.fusion_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim//2, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(embed_dim//2, embed_dim//4, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            ) for _ in range(2)
        ])
        
        # Dynamic embedding fusion
        self.dynamic_fusion = nn.Sequential(
            nn.Conv2d(embed_dim//4 * 2 + 1, embed_dim//2, kernel_size=3, padding=1),  # +1 for mask
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim//2, embed_dim//4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim//4, 3, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Patch unembedding
        self.patch_unembed = PatchUnembedding(
            img_size=img_size, patch_size=4, 
            embed_dim=embed_dim, out_chans=3
        )
        
        # Recursive permutation for encryption
        if use_encryption:
            self.recursive_permutation = RecursivePermutation()
        
        # Final refinement layers
        self.refinement = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, padding=1),  # cover + initial_container
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, cover_image: torch.Tensor, secret_images) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with dynamic embedding.
        
        Returns:
            Tuple of (container_image, attention_heatmap, embedding_mask)
        """
        B = cover_image.shape[0]
        
        # Handle secret images (single or multiple)
        if isinstance(secret_images, list):
            secret_concat = torch.cat(secret_images, dim=1)
        else:
            secret_concat = secret_images
        
        # Apply encryption if enabled
        if self.use_encryption and hasattr(self, 'recursive_permutation'):
            if isinstance(secret_images, list):
                encrypted_secrets = []
                for secret in secret_images:
                    encrypted = self.recursive_permutation.encrypt_batch(secret)
                    encrypted_secrets.append(encrypted)
                secret_concat = torch.cat(encrypted_secrets, dim=1)
            else:
                secret_concat = self.recursive_permutation.encrypt_batch(secret_images)
        
        # Concatenate cover and secret images
        combined_input = torch.cat([cover_image, secret_concat], dim=1)
        
        # Extract features and attention weights
        features, attention_weights = self.swin_encoder(combined_input)
        
        # Generate attention heatmap and embedding mask
        attention_heatmap, embedding_mask = self.attention_extractor(
            attention_weights, mask_type='inverse'
        )
        
        # Fix embedding mask batch dimension if needed
        if embedding_mask.shape[0] != B:
            if embedding_mask.shape[0] > B:
                embedding_mask = embedding_mask[:B]
            else:
                repeat_factor = (B + embedding_mask.shape[0] - 1) // embedding_mask.shape[0]
                embedding_mask = embedding_mask.repeat(repeat_factor, 1, 1, 1)[:B]
        
        # Convert features back to spatial format
        patch_resolution = self.img_size // 4
        features_spatial = features.transpose(1, 2).view(
            B, self.embed_dim, patch_resolution, patch_resolution
        )
        
        # Upsample features to image size
        features_upsampled = F.interpolate(
            features_spatial, size=(self.img_size, self.img_size), 
            mode='bilinear', align_corners=False
        )
        
        # Apply fusion layers
        fusion_outputs = []
        for i, fusion_layer in enumerate(self.fusion_layers):
            fusion_out = fusion_layer(features_upsampled)
            fusion_outputs.append(fusion_out)
        
        # Ensure embedding mask has the same spatial dimensions as fusion outputs
        target_size = fusion_outputs[0].shape[-2:]  # Get H, W from first fusion output
        
        if embedding_mask.shape[-2:] != target_size:
            embedding_mask_resized = F.interpolate(
                embedding_mask, size=target_size, 
                mode='bilinear', align_corners=False
            )
        else:
            embedding_mask_resized = embedding_mask
        
        # Ensure all tensors have the same batch dimension before concatenation
        for i, tensor in enumerate(fusion_outputs):
            if tensor.shape[0] != B:
                if tensor.shape[0] > B:
                    fusion_outputs[i] = tensor[:B]
                else:
                    repeat_factor = (B + tensor.shape[0] - 1) // tensor.shape[0]
                    fusion_outputs[i] = tensor.repeat(repeat_factor, 1, 1, 1)[:B]
        
        if embedding_mask_resized.shape[0] != B:
            if embedding_mask_resized.shape[0] > B:
                embedding_mask_resized = embedding_mask_resized[:B]
            else:
                repeat_factor = (B + embedding_mask_resized.shape[0] - 1) // embedding_mask_resized.shape[0]
                embedding_mask_resized = embedding_mask_resized.repeat(repeat_factor, 1, 1, 1)[:B]

        # Combine fusion outputs with embedding mask
        combined_features = torch.cat(fusion_outputs + [embedding_mask_resized], dim=1)
        
        # Dynamic embedding with mask guidance
        embedded_features = self.dynamic_fusion(combined_features)
        
        # Upsample embedding features to image size if needed
        if embedded_features.shape[-2:] != (self.img_size, self.img_size):
            embedded_features = F.interpolate(
                embedded_features, size=(self.img_size, self.img_size), 
                mode='bilinear', align_corners=False
            )
        
        # Apply mask weighting (high mask value → more embedding)
        masked_embedding = embedded_features * embedding_mask
        
        # Generate initial container through patch unembedding
        initial_container = self.patch_unembed(features)
        
        # Final refinement with residual connection
        refinement_input = torch.cat([cover_image, initial_container], dim=1)
        refined_container = self.refinement(refinement_input)
        
        # Add masked embedding to create final container
        container_image = refined_container + masked_embedding
        
        # Ensure output is in valid range
        container_image = torch.clamp(container_image, 0, 1)
        
        return container_image, attention_heatmap, embedding_mask


class SharedAttentionExtractionNetwork(nn.Module):
    """
    Strategy 1: Improved Shared Attention Module for Extraction.
    Extracts secrets by learning residual differences with proper attention guidance.
    """
    
    def __init__(self, img_size: int = 144, embed_dim: int = 48, num_secret_images: int = 1,
                 use_encryption: bool = False, depths: List[int] = [2, 2], 
                 num_heads: List[int] = [3, 6], window_size: int = 7):
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.num_secret_images = num_secret_images
        self.use_encryption = use_encryption
        
        # Container analysis encoder (same architecture as hiding network)
        self.swin_encoder = SwinTransformerEncoderWithAttention(
            img_size=img_size, patch_size=4, in_chans=3,
            embed_dim=embed_dim, depths=depths, num_heads=num_heads,
            window_size=window_size, mlp_ratio=2., drop_path_rate=0.1
        )
        
        # Shared attention extractor (same as hiding network)
        self.attention_extractor = AttentionHeatmapExtractor(
            img_size=img_size, patch_size=4, window_size=window_size,
            embed_dim=embed_dim, num_heads=num_heads[0]
        )
        
        # Residual extraction network - learns to extract embedded differences
        self.residual_extractor = nn.Sequential(
            # Initial feature extraction
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # Attention-guided processing
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Attention-guided refinement with improved color preservation
        self.attention_guided_refinement = nn.Sequential(
            nn.Conv2d(16 + 1, 32, kernel_size=3, padding=1),  # +1 for attention mask
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3 * num_secret_images, kernel_size=3, padding=1),
        )
        
        # Color-preserving final reconstruction
        self.final_reconstruction = nn.Sequential(
            nn.Conv2d(3 * num_secret_images, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # Color enhancement layer
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 3 * num_secret_images, kernel_size=1),
            nn.Sigmoid()  # Keep sigmoid for final output normalization
        )
        
        # Add color correction layer for better color fidelity
        self.color_correction = nn.Sequential(
            nn.Conv2d(3 * num_secret_images, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3 * num_secret_images, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Recursive permutation for decryption
        if use_encryption:
            self.recursive_permutation = RecursivePermutation()
    
    def forward(self, container_image: torch.Tensor):
        """Extract secrets using improved residual learning approach."""
        B = container_image.shape[0]
        
        # Extract features and attention weights from container
        features, attention_weights = self.swin_encoder(container_image)
        
        # Generate attention heatmap and extraction mask (same as hiding)
        attention_heatmap, extraction_mask = self.attention_extractor(
            attention_weights, mask_type='inverse'
        )
        
        # Fix extraction mask batch dimension if needed
        if extraction_mask.shape[0] != B:
            if extraction_mask.shape[0] > B:
                extraction_mask = extraction_mask[:B]
            else:
                repeat_factor = (B + extraction_mask.shape[0] - 1) // extraction_mask.shape[0]
                extraction_mask = extraction_mask.repeat(repeat_factor, 1, 1, 1)[:B]
        
        # Extract residual features from container image
        residual_features = self.residual_extractor(container_image)
        
        # Ensure extraction mask matches residual features size
        if extraction_mask.shape[-2:] != residual_features.shape[-2:]:
            extraction_mask = F.interpolate(
                extraction_mask, size=residual_features.shape[-2:], 
                mode='bilinear', align_corners=False
            )
        
        # Combine residual features with attention guidance
        guided_features = torch.cat([residual_features, extraction_mask], dim=1)
        
        # Apply attention-guided refinement
        refined_output = self.attention_guided_refinement(guided_features)
        
        # Color-preserving final reconstruction
        extracted_secrets = self.final_reconstruction(refined_output)
        
        # Apply color correction for better color fidelity
        extracted_secrets = self.color_correction(extracted_secrets)
        
        # Apply decryption if enabled
        if self.use_encryption and hasattr(self, 'recursive_permutation'):
            extracted_secrets = self.recursive_permutation.decrypt_batch(extracted_secrets)
        
        # Split into individual secrets if multiple
        if self.num_secret_images == 1:
            return extracted_secrets
        else:
            return torch.split(extracted_secrets, 3, dim=1)


class AttentionGuidedExtractionNetwork(nn.Module):
    """
    Strategy 2: Improved Attention-Guided Multi-Scale Extraction.
    Uses multi-scale processing with proper residual learning.
    """
    
    def __init__(self, img_size: int = 144, embed_dim: int = 48, num_secret_images: int = 1,
                 use_encryption: bool = False, depths: List[int] = [2, 2], 
                 num_heads: List[int] = [3, 6], window_size: int = 7):
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.num_secret_images = num_secret_images
        self.use_encryption = use_encryption
        
        # Container analysis network (same as hiding network)
        self.container_encoder = SwinTransformerEncoderWithAttention(
            img_size=img_size, patch_size=4, in_chans=3,
            embed_dim=embed_dim, depths=depths, num_heads=num_heads,
            window_size=window_size, mlp_ratio=2., drop_path_rate=0.1
        )
        
        # Multi-scale residual extraction branches
        self.extraction_branches = nn.ModuleList([
            # Fine-scale branch (3x3 kernels)
            nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 8, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            ),
            # Medium-scale branch (5x5 kernels)
            nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 16, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 8, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            ),
            # Coarse-scale branch (7x7 kernels)
            nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=7, padding=3),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 16, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 8, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            )
        ])
        
        # Attention guidance processor
        self.attention_processor = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim//2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim//2, embed_dim//4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim//4, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Multi-scale fusion with improved color preservation
        self.multi_scale_fusion = nn.Sequential(
            nn.Conv2d(8 * 3 + 1, 64, kernel_size=3, padding=1),  # +1 for attention
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3 * num_secret_images, kernel_size=3, padding=1),
            # Remove Tanh to avoid color compression
        )
        
        # Color-preserving secret reconstruction
        self.secret_reconstruction = nn.Sequential(
            nn.Conv2d(3 * num_secret_images, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # Color enhancement layers
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 3 * num_secret_images, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Color correction layer for Strategy 2
        self.color_correction = nn.Sequential(
            nn.Conv2d(3 * num_secret_images, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3 * num_secret_images, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Recursive permutation for decryption
        if use_encryption:
            self.recursive_permutation = RecursivePermutation()
    
    def forward(self, container_image: torch.Tensor):
        """Extract secrets using improved multi-scale attention-guided approach."""
        B = container_image.shape[0]
        
        # Analyze container with Swin Transformer
        features, attention_weights = self.container_encoder(container_image)
        
        # Convert features to spatial format
        patch_resolution = self.img_size // 4
        features_spatial = features.transpose(1, 2).view(
            B, self.embed_dim, patch_resolution, patch_resolution
        )
        
        # Generate attention guidance
        features_upsampled = F.interpolate(
            features_spatial, size=(self.img_size, self.img_size), 
            mode='bilinear', align_corners=False
        )
        attention_guidance = self.attention_processor(features_upsampled)
        
        # Multi-scale extraction with residual learning
        branch_outputs = []
        for branch in self.extraction_branches:
            branch_out = branch(container_image)
            # Apply attention weighting to focus on embedded regions
            weighted_out = branch_out * attention_guidance
            branch_outputs.append(weighted_out)
        
        # Combine all branches with attention guidance
        combined_features = torch.cat(branch_outputs + [attention_guidance], dim=1)
        
        # Multi-scale fusion
        fused_output = self.multi_scale_fusion(combined_features)
        
        # Color-preserving secret reconstruction
        extracted_secrets = self.secret_reconstruction(fused_output)
        
        # Color correction for Strategy 2
        extracted_secrets = self.color_correction(extracted_secrets)
        
        # Apply decryption if enabled
        if self.use_encryption and hasattr(self, 'recursive_permutation'):
            extracted_secrets = self.recursive_permutation.decrypt_batch(extracted_secrets)
        
        # Split into individual secrets if multiple
        if self.num_secret_images == 1:
            return extracted_secrets
        else:
            return torch.split(extracted_secrets, 3, dim=1)


class DynamicTRPStegModel(nn.Module):
    """
    Complete Dynamic TRPSteg Model with both extraction strategies.
    CPU/GPU optimized for 50 epochs training.
    """
    
    def __init__(self, img_size: int = 144, embed_dim: int = 48, num_secret_images: int = 1,
                 use_encryption: bool = False, extraction_strategy: str = 'both', window_size: int = 7):
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.num_secret_images = num_secret_images
        self.use_encryption = use_encryption
        self.extraction_strategy = extraction_strategy
        
        # CPU-optimized parameters
        depths = [2, 2]  # Reduced depth for faster training
        num_heads = [3, 6]  # Reduced heads for CPU efficiency
        
        # Hiding network with dynamic embedding
        self.hiding_network = DynamicHidingNetwork(
            img_size=img_size, embed_dim=embed_dim, 
            num_secret_images=num_secret_images,
            use_encryption=use_encryption,
            depths=depths, num_heads=num_heads, window_size=window_size
        )
        
        # Extraction networks (both strategies)
        if extraction_strategy in ['shared', 'both']:
            self.extraction_network_strategy1 = SharedAttentionExtractionNetwork(
                img_size=img_size, embed_dim=embed_dim,
                num_secret_images=num_secret_images,
                use_encryption=use_encryption,
                depths=depths, num_heads=num_heads, window_size=window_size
            )
        
        if extraction_strategy in ['guided', 'both']:
            self.extraction_network_strategy2 = AttentionGuidedExtractionNetwork(
                img_size=img_size, embed_dim=embed_dim,
                num_secret_images=num_secret_images,
                use_encryption=use_encryption,
                depths=depths, num_heads=num_heads, window_size=window_size
            )
    
    def hide(self, cover_image: torch.Tensor, secret_images) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hide secret images in cover image."""
        return self.hiding_network(cover_image, secret_images)
    
    def extract_strategy1(self, container_image: torch.Tensor):
        """Extract using Strategy 1: Shared Attention Module."""
        if hasattr(self, 'extraction_network_strategy1'):
            return self.extraction_network_strategy1(container_image)
        else:
            raise ValueError("Strategy 1 extraction network not initialized")
    
    def extract_strategy2(self, container_image: torch.Tensor):
        """Extract using Strategy 2: Attention-Guided Processing."""
        if hasattr(self, 'extraction_network_strategy2'):
            return self.extraction_network_strategy2(container_image)
        else:
            raise ValueError("Strategy 2 extraction network not initialized")
    
    def forward(self, cover_image: torch.Tensor, secret_images, mode: str = 'complete'):
        """
        Forward pass with different modes.
        
        Args:
            mode: 'hide', 'extract_s1', 'extract_s2', 'complete'
        """
        if mode == 'hide':
            return self.hide(cover_image, secret_images)
        
        elif mode == 'extract_s1':
            return self.extract_strategy1(cover_image)  # container_image in this case
        
        elif mode == 'extract_s2':
            return self.extract_strategy2(cover_image)  # container_image in this case
        
        elif mode == 'complete':
            # Complete pipeline: hide then extract with both strategies
            container_image, attention_heatmap, embedding_mask = self.hide(cover_image, secret_images)
            
            results = {
                'container_image': container_image,
                'attention_heatmap': attention_heatmap,
                'embedding_mask': embedding_mask
            }
            
            if hasattr(self, 'extraction_network_strategy1'):
                extracted_s1 = self.extract_strategy1(container_image)
                results['extracted_strategy1'] = extracted_s1
            
            if hasattr(self, 'extraction_network_strategy2'):
                extracted_s2 = self.extract_strategy2(container_image)
                results['extracted_strategy2'] = extracted_s2
            
            return results
        
        else:
            raise ValueError(f"Unknown mode: {mode}")


class DynamicTRPStegLoss(nn.Module):
    """Enhanced loss function for Dynamic TRPSteg with improved extraction training."""
    
    def __init__(self, beta: float = 2.0, gamma: float = 0.5, strategy_weight: float = 0.5, 
                 perceptual_weight: float = 0.1):
        super().__init__()
        self.beta = beta  # Increased weight for extraction loss
        self.gamma = gamma  # Weight for attention consistency
        self.strategy_weight = strategy_weight  # Weight between strategies
        self.perceptual_weight = perceptual_weight  # Weight for perceptual loss
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
        self.huber_loss = nn.SmoothL1Loss()
    
    def perceptual_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate perceptual loss using gradient differences."""
        # Calculate gradients in x and y directions
        def gradient_x(img):
            return img[:, :, :, :-1] - img[:, :, :, 1:]
        
        def gradient_y(img):
            return img[:, :, :-1, :] - img[:, :, 1:, :]
        
        # Compute gradients
        pred_grad_x = gradient_x(pred)
        pred_grad_y = gradient_y(pred)
        target_grad_x = gradient_x(target)
        target_grad_y = gradient_y(target)
        
        # Perceptual loss based on gradient differences
        grad_loss_x = self.l1_loss(pred_grad_x, target_grad_x)
        grad_loss_y = self.l1_loss(pred_grad_y, target_grad_y)
        
        return grad_loss_x + grad_loss_y

    def color_fidelity_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate color-specific loss to preserve color information."""
        # Color channel-wise loss
        channel_loss = 0
        for c in range(3):  # RGB channels
            channel_loss += self.mse_loss(pred[:, c:c+1], target[:, c:c+1])
        
        # Color histogram loss (simplified)
        pred_mean = torch.mean(pred, dim=[2, 3], keepdim=True)
        target_mean = torch.mean(target, dim=[2, 3], keepdim=True)
        color_mean_loss = self.mse_loss(pred_mean, target_mean)
        
        # Color variance loss
        pred_var = torch.var(pred, dim=[2, 3], keepdim=True)
        target_var = torch.var(target, dim=[2, 3], keepdim=True)
        color_var_loss = self.mse_loss(pred_var, target_var)
        
        return channel_loss + 0.5 * color_mean_loss + 0.3 * color_var_loss
    
    def saturation_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate saturation loss to preserve color saturation."""
        # Convert to HSV-like representation (simplified)
        pred_max = torch.max(pred, dim=1, keepdim=True)[0]
        pred_min = torch.min(pred, dim=1, keepdim=True)[0]
        pred_sat = (pred_max - pred_min) / (pred_max + 1e-8)
        
        target_max = torch.max(target, dim=1, keepdim=True)[0]
        target_min = torch.min(target, dim=1, keepdim=True)[0]
        target_sat = (target_max - target_min) / (target_max + 1e-8)
        
        return self.mse_loss(pred_sat, target_sat)    
    
    def forward(self, cover_image: torch.Tensor, results: Dict, secret_images):
        """
        Calculate comprehensive loss for dynamic embedding with improved extraction training.
        
        Args:
            cover_image: Original cover image
            results: Dictionary from model forward pass
            secret_images: Original secret images
        """
        losses = {}
        
        # Hiding loss (cover vs container) - use Huber loss for robustness
        container_image = results['container_image']
        hiding_loss = self.huber_loss(cover_image, container_image)
        losses['hiding_loss'] = hiding_loss
        
        # Prepare secret images for comparison
        if isinstance(secret_images, list):
            secret_concat = torch.cat(secret_images, dim=1)
        else:
            secret_concat = secret_images
        
        # Extraction losses for both strategies with multiple loss components
        total_extraction_loss = 0
        strategy_count = 0
        
        # Strategy 1 loss
        if 'extracted_strategy1' in results:
            extracted_s1 = results['extracted_strategy1']
            
            if isinstance(extracted_s1, tuple) or isinstance(extracted_s1, list):
                extracted_concat = torch.cat(extracted_s1, dim=1)
            else:
                extracted_concat = extracted_s1
            
            # Multiple loss components for better training
            mse_loss_s1 = self.mse_loss(secret_concat, extracted_concat)
            l1_loss_s1 = self.l1_loss(secret_concat, extracted_concat)
            perceptual_loss_s1 = self.perceptual_loss(extracted_concat, secret_concat)
            color_fidelity_loss_s1 = self.color_fidelity_loss(extracted_concat, secret_concat)
            saturation_loss_s1 = self.saturation_loss(extracted_concat, secret_concat)
            
            # Combined extraction loss for strategy 1 with color preservation
            extraction_loss_s1 = (mse_loss_s1 + 0.5 * l1_loss_s1 + 
                                 self.perceptual_weight * perceptual_loss_s1 +
                                 0.2 * color_fidelity_loss_s1 +
                                 0.1 * saturation_loss_s1)
            
            losses['extraction_loss_s1'] = extraction_loss_s1
            losses['mse_loss_s1'] = mse_loss_s1
            losses['l1_loss_s1'] = l1_loss_s1
            losses['perceptual_loss_s1'] = perceptual_loss_s1
            losses['color_fidelity_loss_s1'] = color_fidelity_loss_s1
            losses['saturation_loss_s1'] = saturation_loss_s1
            
            total_extraction_loss += extraction_loss_s1 * self.strategy_weight
            strategy_count += 1
        
        # Strategy 2 loss
        if 'extracted_strategy2' in results:
            extracted_s2 = results['extracted_strategy2']
            
            if isinstance(extracted_s2, tuple) or isinstance(extracted_s2, list):
                extracted_concat = torch.cat(extracted_s2, dim=1)
            else:
                extracted_concat = extracted_s2
            
            # Multiple loss components for better training
            mse_loss_s2 = self.mse_loss(secret_concat, extracted_concat)
            l1_loss_s2 = self.l1_loss(secret_concat, extracted_concat)
            perceptual_loss_s2 = self.perceptual_loss(extracted_concat, secret_concat)
            color_fidelity_loss_s2 = self.color_fidelity_loss(extracted_concat, secret_concat)
            saturation_loss_s2 = self.saturation_loss(extracted_concat, secret_concat)
            
            # Combined extraction loss for strategy 2 with color preservation
            extraction_loss_s2 = (mse_loss_s2 + 0.5 * l1_loss_s2 + 
                                 self.perceptual_weight * perceptual_loss_s2 +
                                 0.2 * color_fidelity_loss_s2 +
                                 0.1 * saturation_loss_s2)
            
            losses['extraction_loss_s2'] = extraction_loss_s2
            losses['mse_loss_s2'] = mse_loss_s2
            losses['l1_loss_s2'] = l1_loss_s2
            losses['perceptual_loss_s2'] = perceptual_loss_s2
            losses['color_fidelity_loss_s2'] = color_fidelity_loss_s2
            losses['saturation_loss_s2'] = saturation_loss_s2
            
            total_extraction_loss += extraction_loss_s2 * (1 - self.strategy_weight)
            strategy_count += 1
        
        if strategy_count > 0:
            total_extraction_loss = total_extraction_loss / strategy_count
        
        losses['total_extraction_loss'] = total_extraction_loss
        
        # Attention consistency loss (optional)
        attention_consistency_loss = 0
        if 'attention_heatmap' in results and 'embedding_mask' in results:
            attention_heatmap = results['attention_heatmap']
            embedding_mask = results['embedding_mask']
            
            # Fix batch dimension mismatch first
            B = embedding_mask.shape[0]  # Use embedding_mask batch size as reference
            if attention_heatmap.shape[0] != B:
                if attention_heatmap.shape[0] > B:
                    # Take first B samples
                    attention_heatmap = attention_heatmap[:B]
                else:
                    # Repeat to match batch size
                    repeat_factor = (B + attention_heatmap.shape[0] - 1) // attention_heatmap.shape[0]
                    attention_heatmap = attention_heatmap.repeat(repeat_factor, 1, 1, 1)[:B]
            
            # Ensure same spatial size for consistency loss
            if attention_heatmap.shape[-2:] != embedding_mask.shape[-2:]:
                attention_heatmap = F.interpolate(
                    attention_heatmap, size=embedding_mask.shape[-2:], 
                    mode='bilinear', align_corners=False
                )
            
            attention_consistency_loss = self.mse_loss(attention_heatmap, embedding_mask)
            losses['attention_consistency_loss'] = attention_consistency_loss
        
        # Total loss with improved weighting
        total_loss = (hiding_loss + 
                     self.beta * total_extraction_loss + 
                     self.gamma * attention_consistency_loss)
        
        losses['total_loss'] = total_loss
        
        return total_loss, losses


def create_dynamic_trpsteg_model(config: Dict[str, Any]) -> DynamicTRPStegModel:
    """Factory function to create Dynamic TRPSteg model variants."""
    model_type = config.get('model_type', 'DynamicTRPSteg_H1')
    
    if model_type == 'DynamicTRPSteg_H1':
        return DynamicTRPStegModel(
            img_size=config.get('img_size', 144),
            embed_dim=config.get('embed_dim', 48),
            num_secret_images=1,
            use_encryption=False,
            extraction_strategy='both',
            window_size=config.get('window_size', 7)
        )
    elif model_type == 'DynamicTRPSteg_H2':
        return DynamicTRPStegModel(
            img_size=config.get('img_size', 144),
            embed_dim=config.get('embed_dim', 48),
            num_secret_images=2,
            use_encryption=False,
            extraction_strategy='both',
            window_size=config.get('window_size', 7)
        )
    elif model_type == 'DynamicTRPSteg_Enc':
        return DynamicTRPStegModel(
            img_size=config.get('img_size', 144),
            embed_dim=config.get('embed_dim', 48),
            num_secret_images=1,
            use_encryption=True,
            extraction_strategy='both',
            window_size=config.get('window_size', 7)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def test_dynamic_trpsteg_model():
    """Test function for Dynamic TRPSteg model."""
    print("Testing Dynamic TRPSteg Model...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Test configuration
    config = {
        'model_type': 'DynamicTRPSteg_H1',
        'img_size': 144,
        'embed_dim': 48,
        'window_size': 6
    }
    
    # Create model
    model = create_dynamic_trpsteg_model(config).to(device)
    
    # Create test data
    B = 2
    cover_image = torch.rand(B, 3, 144, 144).to(device)
    secret_image = torch.rand(B, 3, 144, 144).to(device)
    
    # Test complete pipeline
    with torch.no_grad():
        results = model(cover_image, secret_image, mode='complete')
    
    print(f"Cover image shape: {cover_image.shape}")
    print(f"Secret image shape: {secret_image.shape}")
    print(f"Container image shape: {results['container_image'].shape}")
    print(f"Attention heatmap shape: {results['attention_heatmap'].shape}")
    print(f"Embedding mask shape: {results['embedding_mask'].shape}")
    
    if 'extracted_strategy1' in results:
        print(f"Extracted Strategy 1 shape: {results['extracted_strategy1'].shape}")
    if 'extracted_strategy2' in results:
        print(f"Extracted Strategy 2 shape: {results['extracted_strategy2'].shape}")
    
    # Test loss function
    criterion = DynamicTRPStegLoss(beta=1.0)
    loss, loss_dict = criterion(cover_image, results, secret_image)
    
    print(f"Total loss: {loss.item():.6f}")
    for key, value in loss_dict.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: {value.item():.6f}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    print("✓ Dynamic TRPSteg Model test passed!")
    
    return model, results, loss_dict


if __name__ == "__main__":
    test_dynamic_trpsteg_model()
