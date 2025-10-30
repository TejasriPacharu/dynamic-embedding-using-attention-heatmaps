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
        print(f"Features shape: {features.shape}")
        print(f"Number of attention weight tensors: {len(attention_weights)}")
        for i, attn in enumerate(attention_weights):
            if attn is not None:
                print(f"  attention_weights[{i}] shape: {attn.shape}")
        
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
        print(f"Generated attention_heatmap shape: {attention_heatmap.shape}")
        print(f"Generated embedding_mask shape: {embedding_mask.shape}")
        
        # Fix embedding mask batch dimension if needed
        if embedding_mask.shape[0] != B:
            print(f"WARNING: Embedding mask batch dimension mismatch. Expected {B}, got {embedding_mask.shape[0]}")
            if embedding_mask.shape[0] > B:
                # Take the first B samples
                embedding_mask = embedding_mask[:B]
                print(f"Corrected embedding mask shape: {embedding_mask.shape}")
            else:
                # Repeat the mask to match batch size
                repeat_factor = (B + embedding_mask.shape[0] - 1) // embedding_mask.shape[0]
                embedding_mask = embedding_mask.repeat(repeat_factor, 1, 1, 1)[:B]
                print(f"Corrected embedding mask shape: {embedding_mask.shape}")
        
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
            print(f"Fusion layer {i} output shape: {fusion_out.shape}")
            fusion_outputs.append(fusion_out)
        
        print(f"Embedding mask shape: {embedding_mask.shape}")
        
        # Ensure embedding mask has the same spatial dimensions as fusion outputs
        # Resize embedding mask to match fusion output dimensions if needed
        target_size = fusion_outputs[0].shape[-2:]  # Get H, W from first fusion output
        print(f"Target size for resizing: {target_size}")
        
        if embedding_mask.shape[-2:] != target_size:
            print(f"Resizing embedding mask from {embedding_mask.shape} to match target size {target_size}")
            embedding_mask_resized = F.interpolate(
                embedding_mask, size=target_size, 
                mode='bilinear', align_corners=False
            )
            print(f"Resized embedding mask shape: {embedding_mask_resized.shape}")
        else:
            embedding_mask_resized = embedding_mask
            print(f"No resizing needed, using original embedding mask shape: {embedding_mask_resized.shape}")
        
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
        
        # Dynamic embedding fusion
        embedding_residual = self.dynamic_fusion(combined_features)
        
        # Upsample embedding residual to image size if needed
        if embedding_residual.shape[-2:] != (self.img_size, self.img_size):
            embedding_residual = F.interpolate(
                embedding_residual, size=(self.img_size, self.img_size), 
                mode='bilinear', align_corners=False
            )
        
        # Apply mask-guided embedding using original full-resolution mask
        masked_residual = embedding_residual * embedding_mask
            
        # Generate initial container
        initial_container = cover_image + masked_residual
        initial_container = torch.clamp(initial_container, 0, 1)
        
        # Final refinement
        refinement_input = torch.cat([cover_image, initial_container], dim=1)
        container_image = self.refinement(refinement_input)
        
        return container_image, attention_heatmap, embedding_mask


class SharedAttentionExtractionNetwork(nn.Module):
    """
    Strategy 1: Shared Attention Module for Extraction.
    Uses the same attention mechanism as hiding network.
    """
    
    def __init__(self, img_size: int = 144, embed_dim: int = 48, num_secret_images: int = 1,
                 use_encryption: bool = False, depths: List[int] = [2, 2], 
                 num_heads: List[int] = [3, 6], window_size: int = 7):
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.num_secret_images = num_secret_images
        self.use_encryption = use_encryption
        
        # Swin Transformer encoder for container analysis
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
        
        # Extraction layers with attention guidance
        self.extraction_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim//2, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(embed_dim//2, embed_dim//4, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            ) for _ in range(2)
        ])
        
        # Dynamic extraction fusion
        self.dynamic_extraction = nn.Sequential(
            nn.Conv2d(embed_dim//4 * 2 + 1, embed_dim//2, kernel_size=3, padding=1),  # +1 for mask
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim//2, embed_dim//4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim//4, 3 * num_secret_images, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Recursive permutation for decryption
        if use_encryption:
            self.recursive_permutation = RecursivePermutation()
        
        # Final secret reconstruction
        self.secret_reconstruction = nn.Sequential(
            nn.Conv2d(3 * num_secret_images, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3 * num_secret_images, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, container_image: torch.Tensor):
        """Extract secrets using shared attention mechanism."""
        B = container_image.shape[0]
        
        # Extract features and attention weights from container
        features, attention_weights = self.swin_encoder(container_image)
        
        # Generate same attention heatmap and extraction mask as hiding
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
        
        # Convert features to spatial format
        patch_resolution = self.img_size // 4
        features_spatial = features.transpose(1, 2).view(
            B, self.embed_dim, patch_resolution, patch_resolution
        )
        
        # Upsample features
        features_upsampled = F.interpolate(
            features_spatial, size=(self.img_size, self.img_size), 
            mode='bilinear', align_corners=False
        )
        
        # Apply extraction layers
        extraction_outputs = []
        for extraction_layer in self.extraction_layers:
            extraction_out = extraction_layer(features_upsampled)
            extraction_outputs.append(extraction_out)
        
        # Ensure all tensors have the same batch dimension before concatenation
        for i, tensor in enumerate(extraction_outputs):
            if tensor.shape[0] != B:
                if tensor.shape[0] > B:
                    extraction_outputs[i] = tensor[:B]
                else:
                    repeat_factor = (B + tensor.shape[0] - 1) // tensor.shape[0]
                    extraction_outputs[i] = tensor.repeat(repeat_factor, 1, 1, 1)[:B]
        
        if extraction_mask.shape[0] != B:
            if extraction_mask.shape[0] > B:
                extraction_mask = extraction_mask[:B]
            else:
                repeat_factor = (B + extraction_mask.shape[0] - 1) // extraction_mask.shape[0]
                extraction_mask = extraction_mask.repeat(repeat_factor, 1, 1, 1)[:B]
        
        # Ensure extraction mask has the same spatial dimensions as extraction outputs
        target_size = extraction_outputs[0].shape[-2:]
        if extraction_mask.shape[-2:] != target_size:
            extraction_mask = F.interpolate(
                extraction_mask, size=target_size, 
                mode='bilinear', align_corners=False
            )
        
        # Combine with extraction mask
        combined_features = torch.cat(extraction_outputs + [extraction_mask], dim=1)
        
        # Dynamic extraction with mask guidance
        extracted_features = self.dynamic_extraction(combined_features)
        
        # Apply inverse mask weighting (high embedding → high extraction focus)
        masked_extraction = extracted_features * extraction_mask
        
        # Final secret reconstruction
        reconstructed_secrets = self.secret_reconstruction(masked_extraction)
        
        # Split into individual secrets
        if self.num_secret_images == 1:
            secret_output = reconstructed_secrets
        else:
            secret_output = torch.split(reconstructed_secrets, 3, dim=1)
        
        # Apply decryption if enabled
        if self.use_encryption and hasattr(self, 'recursive_permutation'):
            if isinstance(secret_output, tuple):
                decrypted_secrets = []
                for secret in secret_output:
                    decrypted = self.recursive_permutation.decrypt_batch(secret)
                    decrypted_secrets.append(decrypted)
                secret_output = decrypted_secrets
            else:
                secret_output = self.recursive_permutation.decrypt_batch(secret_output)
        
        return secret_output


class AttentionGuidedExtractionNetwork(nn.Module):
    """
    Strategy 2: Attention-Guided Feature Processing for Extraction.
    Uses attention to guide feature extraction process.
    """
    
    def __init__(self, img_size: int = 144, embed_dim: int = 48, num_secret_images: int = 1,
                 use_encryption: bool = False, depths: List[int] = [2, 2], 
                 num_heads: List[int] = [3, 6], window_size: int = 7):
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.num_secret_images = num_secret_images
        self.use_encryption = use_encryption
        
        # Container analysis network
        self.container_encoder = SwinTransformerEncoderWithAttention(
            img_size=img_size, patch_size=4, in_chans=3,
            embed_dim=embed_dim, depths=depths, num_heads=num_heads,
            window_size=window_size, mlp_ratio=2., drop_path_rate=0.1
        )
        
        # Attention-guided feature processor
        self.attention_processor = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim//2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim//2, embed_dim//4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim//4, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Multi-scale extraction layers
        self.extraction_branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 8, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 8, kernel_size=5, padding=2),
                nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=7, padding=3),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 8, kernel_size=7, padding=3),
                nn.ReLU(inplace=True)
            )
        ])
        
        # Attention-guided fusion
        self.attention_fusion = nn.Sequential(
            nn.Conv2d(8 * 3 + 1, 32, kernel_size=3, padding=1),  # +1 for attention
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3 * num_secret_images, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Recursive permutation for decryption
        if use_encryption:
            self.recursive_permutation = RecursivePermutation()
    
    def forward(self, container_image: torch.Tensor):
        """Extract secrets using attention-guided processing."""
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
        
        # Multi-scale extraction
        branch_outputs = []
        for branch in self.extraction_branches:
            branch_out = branch(container_image)
            # Apply attention weighting
            weighted_out = branch_out * attention_guidance
            branch_outputs.append(weighted_out)
        
        # Combine all branches with attention
        combined_features = torch.cat(branch_outputs + [attention_guidance], dim=1)
        
        # Final extraction with attention fusion
        extracted_secrets = self.attention_fusion(combined_features)
        
        # Split into individual secrets
        if self.num_secret_images == 1:
            secret_output = extracted_secrets
        else:
            secret_output = torch.split(extracted_secrets, 3, dim=1)
        
        # Apply decryption if enabled
        if self.use_encryption and hasattr(self, 'recursive_permutation'):
            if isinstance(secret_output, tuple):
                decrypted_secrets = []
                for secret in secret_output:
                    decrypted = self.recursive_permutation.decrypt_batch(secret)
                    decrypted_secrets.append(decrypted)
                secret_output = decrypted_secrets
            else:
                secret_output = self.recursive_permutation.decrypt_batch(secret_output)
        
        return secret_output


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
    """Enhanced loss function for Dynamic TRPSteg with both strategies."""
    
    def __init__(self, beta: float = 1.0, gamma: float = 0.5, strategy_weight: float = 0.5):
        super().__init__()
        self.beta = beta
        self.gamma = gamma  # Weight for attention consistency
        self.strategy_weight = strategy_weight  # Weight between strategies
        self.mse_loss = nn.MSELoss()
    
    def forward(self, cover_image: torch.Tensor, results: Dict, secret_images):
        """
        Calculate comprehensive loss for dynamic embedding.
        
        Args:
            cover_image: Original cover image
            results: Dictionary from model forward pass
            secret_images: Original secret images
        """
        losses = {}
        
        # Hiding loss (cover vs container)
        container_image = results['container_image']
        hiding_loss = self.mse_loss(cover_image, container_image)
        losses['hiding_loss'] = hiding_loss
        
        # Extraction losses for both strategies
        total_extraction_loss = 0
        strategy_count = 0
        
        if 'extracted_strategy1' in results:
            extracted_s1 = results['extracted_strategy1']
            if isinstance(secret_images, list) and isinstance(extracted_s1, list):
                extraction_loss_s1 = sum(self.mse_loss(s, e) for s, e in zip(secret_images, extracted_s1)) / len(secret_images)
            elif not isinstance(secret_images, list) and not isinstance(extracted_s1, list):
                extraction_loss_s1 = self.mse_loss(secret_images, extracted_s1)
            else:
                # Handle mismatch
                if isinstance(secret_images, list):
                    secret_concat = torch.cat(secret_images, dim=1)
                else:
                    secret_concat = secret_images
                if isinstance(extracted_s1, list):
                    extracted_concat = torch.cat(extracted_s1, dim=1)
                else:
                    extracted_concat = extracted_s1
                extraction_loss_s1 = self.mse_loss(secret_concat, extracted_concat)
            
            losses['extraction_loss_s1'] = extraction_loss_s1
            total_extraction_loss += extraction_loss_s1 * self.strategy_weight
            strategy_count += 1
        
        if 'extracted_strategy2' in results:
            extracted_s2 = results['extracted_strategy2']
            if isinstance(secret_images, list) and isinstance(extracted_s2, list):
                extraction_loss_s2 = sum(self.mse_loss(s, e) for s, e in zip(secret_images, extracted_s2)) / len(secret_images)
            elif not isinstance(secret_images, list) and not isinstance(extracted_s2, list):
                extraction_loss_s2 = self.mse_loss(secret_images, extracted_s2)
            else:
                # Handle mismatch
                if isinstance(secret_images, list):
                    secret_concat = torch.cat(secret_images, dim=1)
                else:
                    secret_concat = secret_images
                if isinstance(extracted_s2, list):
                    extracted_concat = torch.cat(extracted_s2, dim=1)
                else:
                    extracted_concat = extracted_s2
                extraction_loss_s2 = self.mse_loss(secret_concat, extracted_concat)
            
            losses['extraction_loss_s2'] = extraction_loss_s2
            total_extraction_loss += extraction_loss_s2 * (1 - self.strategy_weight)
            strategy_count += 1
        
        if strategy_count > 0:
            total_extraction_loss = total_extraction_loss / strategy_count
        
        losses['total_extraction_loss'] = total_extraction_loss
        
        # Total loss
        total_loss = hiding_loss + self.beta * total_extraction_loss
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
