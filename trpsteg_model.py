import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Union
from swin_transformer import SwinTransformerEncoder, ResidualSwinTransformerBlock, PatchEmbedding, PatchUnembedding
from recursive_permutation import RecursivePermutation


class HidingNetwork(nn.Module):
    """
    Hiding Network based on Swin Transformer for TRPSteg.
    Hides secret image(s) into cover image to generate container image.
    """
    
    def __init__(self, img_size: int = 144, num_secret_images: int = 1, use_encryption: bool = False):
        super().__init__()
        self.img_size = img_size
        self.num_secret_images = num_secret_images
        self.use_encryption = use_encryption
        
        # Input channels: cover (3) + secret images (3 * num_secret_images)
        input_channels = 3 + 3 * num_secret_images
        
        # Shallow Information Hiding Module
        self.shallow_conv = nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1)
        
        # Deep Information Hiding Module
        self.patch_embed = PatchEmbedding(patch_size=4, in_channels=64, embed_dim=96)
        
        # Four Residual Swin Transformer Blocks (RSTB)
        self.rstb_blocks = nn.ModuleList([
            ResidualSwinTransformerBlock(
                dim=96, 
                num_heads=6, 
                window_size=7, 
                mlp_ratio=4.0, 
                qkv_bias=True, 
                drop_path=0.1,
                num_layers=6
            ) for _ in range(4)
        ])
        
        self.layer_norm = nn.LayerNorm(96)
        self.patch_unembed = PatchUnembedding(patch_size=4, out_channels=64, embed_dim=96)
        
        # Deep information hiding conv
        self.deep_conv = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        
        # Construction Container Image Module
        self.container_conv = nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1)
        
        # Recursive permutation for encryption (if enabled)
        if use_encryption:
            self.encryptor = RecursivePermutation()
    
    def forward(self, cover_image: torch.Tensor, secret_images: Union[torch.Tensor, list]) -> torch.Tensor:
        """
        Forward pass of hiding network.
        
        Args:
            cover_image: Cover image tensor (B, 3, H, W)
            secret_images: Secret image(s) tensor (B, 3*num_secret, H, W) or list of tensors
            
        Returns:
            Container image tensor (B, 3, H, W)
        """
        B, C, H, W = cover_image.shape
        
        # Handle secret images input
        if isinstance(secret_images, list):
            secret_concat = torch.cat(secret_images, dim=1)
        else:
            secret_concat = secret_images
        
        # Encrypt secret images if encryption is enabled
        if self.use_encryption and hasattr(self, 'encryptor'):
            # Encrypt each secret image separately
            encrypted_secrets = []
            for i in range(self.num_secret_images):
                secret_img = secret_concat[:, i*3:(i+1)*3, :, :]
                encrypted_secret = self.encryptor.encrypt_image(secret_img)
                encrypted_secrets.append(encrypted_secret)
            secret_concat = torch.cat(encrypted_secrets, dim=1)
        
        # Concatenate cover and secret images
        combined_input = torch.cat([cover_image, secret_concat], dim=1)
        
        # Shallow Information Hiding
        shallow_features = self.shallow_conv(combined_input)
        
        # Deep Information Hiding
        # Patch embedding
        deep_features = self.patch_embed(shallow_features)
        
        # Apply RSTB blocks
        for rstb in self.rstb_blocks:
            deep_features = rstb(deep_features, H // 4, W // 4)
        
        # Layer normalization
        deep_features = self.layer_norm(deep_features)
        
        # Patch unembedding
        deep_features = self.patch_unembed(deep_features, H, W)
        
        # Deep conv
        deep_features = self.deep_conv(deep_features)
        
        # Construction Container Image
        container_image = self.container_conv(deep_features)
        
        # Apply sigmoid to ensure output is in [0, 1] range
        container_image = torch.sigmoid(container_image)
        
        return container_image


class ExtractionNetwork(nn.Module):
    """
    Extraction Network based on Swin Transformer for TRPSteg.
    Extracts secret image(s) from container image.
    """
    
    def __init__(self, img_size: int = 144, num_secret_images: int = 1, use_encryption: bool = False):
        super().__init__()
        self.img_size = img_size
        self.num_secret_images = num_secret_images
        self.use_encryption = use_encryption
        
        # Output channels: secret images (3 * num_secret_images)
        output_channels = 3 * num_secret_images
        
        # Shallow Information Extracting Module
        self.shallow_conv = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        
        # Deep Information Extracting Module
        self.patch_embed = PatchEmbedding(patch_size=4, in_channels=64, embed_dim=96)
        
        # Three Residual Swin Transformer Blocks (RSTB) - fewer than hiding network for speed
        self.rstb_blocks = nn.ModuleList([
            ResidualSwinTransformerBlock(
                dim=96, 
                num_heads=6, 
                window_size=7, 
                mlp_ratio=4.0, 
                qkv_bias=True, 
                drop_path=0.1,
                num_layers=6
            ) for _ in range(3)
        ])
        
        self.layer_norm = nn.LayerNorm(96)
        self.patch_unembed = PatchUnembedding(patch_size=4, out_channels=64, embed_dim=96)
        
        # Deep information extracting conv
        self.deep_conv = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        
        # Construction Extracted Secret Image Module
        self.extraction_conv = nn.Conv2d(64, output_channels, kernel_size=3, stride=1, padding=1)
        
        # Recursive permutation for decryption (if enabled)
        if use_encryption:
            self.decryptor = RecursivePermutation()
    
    def forward(self, container_image: torch.Tensor) -> Union[torch.Tensor, list]:
        """
        Forward pass of extraction network.
        
        Args:
            container_image: Container image tensor (B, 3, H, W)
            
        Returns:
            Extracted secret image(s) tensor (B, 3*num_secret, H, W) or list of tensors
        """
        B, C, H, W = container_image.shape
        
        # Shallow Information Extracting
        shallow_features = self.shallow_conv(container_image)
        
        # Deep Information Extracting
        # Patch embedding
        deep_features = self.patch_embed(shallow_features)
        
        # Apply RSTB blocks
        for rstb in self.rstb_blocks:
            deep_features = rstb(deep_features, H // 4, W // 4)
        
        # Layer normalization
        deep_features = self.layer_norm(deep_features)
        
        # Patch unembedding
        deep_features = self.patch_unembed(deep_features, H, W)
        
        # Deep conv
        deep_features = self.deep_conv(deep_features)
        
        # Construction Extracted Secret Images
        extracted_secrets = self.extraction_conv(deep_features)
        
        # Apply sigmoid to ensure output is in [0, 1] range
        extracted_secrets = torch.sigmoid(extracted_secrets)
        
        # Decrypt secret images if encryption is enabled
        if self.use_encryption and hasattr(self, 'decryptor'):
            decrypted_secrets = []
            for i in range(self.num_secret_images):
                encrypted_secret = extracted_secrets[:, i*3:(i+1)*3, :, :]
                decrypted_secret = self.decryptor.decrypt_image(encrypted_secret)
                decrypted_secrets.append(decrypted_secret)
            extracted_secrets = torch.cat(decrypted_secrets, dim=1)
        
        # Return as list if multiple secret images
        if self.num_secret_images > 1:
            secret_list = []
            for i in range(self.num_secret_images):
                secret_list.append(extracted_secrets[:, i*3:(i+1)*3, :, :])
            return secret_list
        else:
            return extracted_secrets


class TRPStegModel(nn.Module):
    """
    Complete TRPSteg model combining hiding and extraction networks.
    """
    
    def __init__(self, img_size: int = 144, num_secret_images: int = 1, use_encryption: bool = False):
        super().__init__()
        self.img_size = img_size
        self.num_secret_images = num_secret_images
        self.use_encryption = use_encryption
        
        # Initialize networks
        self.hiding_network = HidingNetwork(img_size, num_secret_images, use_encryption)
        self.extraction_network = ExtractionNetwork(img_size, num_secret_images, use_encryption)
    
    def forward(self, cover_image: torch.Tensor, secret_images: Union[torch.Tensor, list], 
                mode: str = 'both') -> Tuple[torch.Tensor, Union[torch.Tensor, list]]:
        """
        Forward pass of complete TRPSteg model.
        
        Args:
            cover_image: Cover image tensor (B, 3, H, W)
            secret_images: Secret image(s) tensor or list of tensors
            mode: 'hide', 'extract', or 'both'
            
        Returns:
            Tuple of (container_image, extracted_secrets) or individual outputs based on mode
        """
        if mode == 'hide':
            container_image = self.hiding_network(cover_image, secret_images)
            return container_image, None
        
        elif mode == 'extract':
            # Assume cover_image is actually container_image in this case
            extracted_secrets = self.extraction_network(cover_image)
            return None, extracted_secrets
        
        else:  # mode == 'both'
            container_image = self.hiding_network(cover_image, secret_images)
            extracted_secrets = self.extraction_network(container_image)
            return container_image, extracted_secrets
    
    def hide(self, cover_image: torch.Tensor, secret_images: Union[torch.Tensor, list]) -> torch.Tensor:
        """Convenience method for hiding only."""
        return self.hiding_network(cover_image, secret_images)
    
    def extract(self, container_image: torch.Tensor) -> Union[torch.Tensor, list]:
        """Convenience method for extraction only."""
        return self.extraction_network(container_image)


class TRPStegLoss(nn.Module):
    """
    Loss function for TRPSteg as described in the paper.
    Combines MSE loss from hiding network and extraction network.
    """
    
    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = beta
        self.mse_loss = nn.MSELoss()
    
    def forward(self, cover_image: torch.Tensor, container_image: torch.Tensor,
                secret_images: Union[torch.Tensor, list], extracted_secrets: Union[torch.Tensor, list]) -> Tuple[torch.Tensor, dict]:
        """
        Calculate TRPSteg loss.
        
        Args:
            cover_image: Original cover image
            container_image: Generated container image
            secret_images: Original secret image(s)
            extracted_secrets: Extracted secret image(s)
            
        Returns:
            Total loss and loss components dictionary
        """
        # Hiding network loss (cover vs container)
        hiding_loss = self.mse_loss(cover_image, container_image)
        
        # Extraction network loss (secret vs extracted)
        if isinstance(secret_images, list) and isinstance(extracted_secrets, list):
            extraction_loss = 0
            for secret, extracted in zip(secret_images, extracted_secrets):
                extraction_loss += self.mse_loss(secret, extracted)
            extraction_loss /= len(secret_images)
        else:
            # Handle tensor inputs
            if isinstance(secret_images, list):
                secret_images = torch.cat(secret_images, dim=1)
            if isinstance(extracted_secrets, list):
                extracted_secrets = torch.cat(extracted_secrets, dim=1)
            extraction_loss = self.mse_loss(secret_images, extracted_secrets)
        
        # Total loss
        total_loss = hiding_loss + self.beta * extraction_loss
        
        loss_dict = {
            'total_loss': total_loss,
            'hiding_loss': hiding_loss,
            'extraction_loss': extraction_loss
        }
        
        return total_loss, loss_dict


def create_trpsteg_model(config: dict) -> TRPStegModel:
    """
    Factory function to create TRPSteg model variants.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        TRPSteg model instance
    """
    model_type = config.get('model_type', 'TRPSteg_H1')
    img_size = config.get('img_size', 144)
    
    if model_type == 'TRPSteg_H1':
        # Hide one secret image
        return TRPStegModel(img_size=img_size, num_secret_images=1, use_encryption=False)
    
    elif model_type == 'TRPSteg_H2':
        # Hide two secret images
        return TRPStegModel(img_size=img_size, num_secret_images=2, use_encryption=False)
    
    elif model_type == 'TRPSteg_Enc':
        # Hide one encrypted secret image
        return TRPStegModel(img_size=img_size, num_secret_images=1, use_encryption=True)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test TRPSteg model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test parameters
    batch_size = 2
    img_size = 144
    
    print("Testing TRPSteg Model...")
    
    # Create test data
    cover_image = torch.randn(batch_size, 3, img_size, img_size).to(device)
    secret_image = torch.randn(batch_size, 3, img_size, img_size).to(device)
    
    print(f"Cover image shape: {cover_image.shape}")
    print(f"Secret image shape: {secret_image.shape}")
    
    # Test TRPSteg_H1 (hide one image)
    print("\n--- Testing TRPSteg_H1 ---")
    config_h1 = {'model_type': 'TRPSteg_H1', 'img_size': img_size}
    model_h1 = create_trpsteg_model(config_h1).to(device)
    
    with torch.no_grad():
        container_image, extracted_secret = model_h1(cover_image, secret_image)
    
    print(f"Container image shape: {container_image.shape}")
    print(f"Extracted secret shape: {extracted_secret.shape}")
    
    # Test loss function
    loss_fn = TRPStegLoss(beta=1.0)
    total_loss, loss_dict = loss_fn(cover_image, container_image, secret_image, extracted_secret)
    
    print(f"Total loss: {total_loss.item():.6f}")
    print(f"Hiding loss: {loss_dict['hiding_loss'].item():.6f}")
    print(f"Extraction loss: {loss_dict['extraction_loss'].item():.6f}")
    
    # Test TRPSteg_H2 (hide two images)
    print("\n--- Testing TRPSteg_H2 ---")
    config_h2 = {'model_type': 'TRPSteg_H2', 'img_size': img_size}
    model_h2 = create_trpsteg_model(config_h2).to(device)
    
    secret_images = [secret_image, torch.randn(batch_size, 3, img_size, img_size).to(device)]
    
    with torch.no_grad():
        container_image_h2, extracted_secrets_h2 = model_h2(cover_image, secret_images)
    
    print(f"Container image shape: {container_image_h2.shape}")
    print(f"Number of extracted secrets: {len(extracted_secrets_h2)}")
    print(f"Extracted secret shapes: {[s.shape for s in extracted_secrets_h2]}")
    
    # Test TRPSteg_Enc (encrypted)
    print("\n--- Testing TRPSteg_Enc ---")
    config_enc = {'model_type': 'TRPSteg_Enc', 'img_size': img_size}
    model_enc = create_trpsteg_model(config_enc).to(device)
    
    with torch.no_grad():
        container_image_enc, extracted_secret_enc = model_enc(cover_image, secret_image)
    
    print(f"Encrypted container image shape: {container_image_enc.shape}")
    print(f"Decrypted extracted secret shape: {extracted_secret_enc.shape}")
    
    print(f"\nModel parameters:")
    print(f"TRPSteg_H1: {sum(p.numel() for p in model_h1.parameters()):,}")
    print(f"TRPSteg_H2: {sum(p.numel() for p in model_h2.parameters()):,}")
    print(f"TRPSteg_Enc: {sum(p.numel() for p in model_enc.parameters()):,}")
    
    print("\n✓ All TRPSteg model tests passed!")
