import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional
from einops import rearrange


class PatchEmbedding(nn.Module):
    """
    Patch Embedding layer for Swin Transformer.
    """
    
    def __init__(self, patch_size: int = 4, in_channels: int = 3, embed_dim: int = 96):
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W)
        Returns:
            Embedded patches of shape (B, H*W/patch_size^2, embed_dim)
        """
        B, C, H, W = x.shape
        
        # Patch embedding
        x = self.proj(x)  # (B, embed_dim, H//patch_size, W//patch_size)
        x = x.flatten(2).transpose(1, 2)  # (B, H*W//patch_size^2, embed_dim)
        x = self.norm(x)
        
        return x


class PatchUnembedding(nn.Module):
    """
    Patch Unembedding layer for Swin Transformer.
    """
    
    def __init__(self, patch_size: int = 4, out_channels: int = 3, embed_dim: int = 96):
        super().__init__()
        self.patch_size = patch_size
        self.out_channels = out_channels
        self.embed_dim = embed_dim
        
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.ConvTranspose2d(embed_dim, out_channels, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, H*W/patch_size^2, embed_dim)
            H: Original height
            W: Original width
        Returns:
            Reconstructed image of shape (B, out_channels, H, W)
        """
        B, L, C = x.shape
        
        x = self.norm(x)
        
        # Reshape to spatial dimensions
        H_patches = H // self.patch_size
        W_patches = W // self.patch_size
        x = x.transpose(1, 2).view(B, C, H_patches, W_patches)
        
        # Patch unembedding
        x = self.proj(x)  # (B, out_channels, H, W)
        
        return x


class WindowAttention(nn.Module):
    """
    Window based multi-head self attention (W-MSA) module with relative position bias.
    """
    
    def __init__(self, dim: int, window_size: Tuple[int, int], num_heads: int, qkv_bias: bool = True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        # Define relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        
        # Get pair-wise relative position indices
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input features with shape (num_windows*B, N, C)
            mask: (0/-inf) mask with shape (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = F.softmax(attn, dim=-1)
        else:
            attn = F.softmax(attn, dim=-1)
        
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        
        return x


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition into non-overlapping windows.
    Args:
        x: (B, H, W, C)
        window_size: Window size
    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """
    Reverse window partition.
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size: Window size
        H: Height of image
        W: Width of image
    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class SwinTransformerLayer(nn.Module):
    """
    Swin Transformer Layer (STL).
    """
    
    def __init__(self, dim: int, num_heads: int, window_size: int = 7, shift_size: int = 0,
                 mlp_ratio: float = 4.0, qkv_bias: bool = True, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim, window_size=(self.window_size, self.window_size), num_heads=num_heads, qkv_bias=qkv_bias
        )
        
        self.drop_path = nn.Identity() if drop_path <= 0.0 else nn.Dropout(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim)
        )
    
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: Input features (B, L, C)
            H: Height
            W: Width
        """
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)
        
        # Cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
        
        # Partition windows
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        
        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows)
        
        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)
        
        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        
        x = x.view(B, H * W, C)
        
        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        
        return x


class ResidualSwinTransformerBlock(nn.Module):
    """
    Residual Swin Transformer Block (RSTB) as described in the paper.
    """
    
    def __init__(self, dim: int, num_heads: int, window_size: int = 7, 
                 mlp_ratio: float = 4.0, qkv_bias: bool = True, drop_path: float = 0.0,
                 num_layers: int = 6):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        
        # Build layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer = SwinTransformerLayer(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path
            )
            self.layers.append(layer)
        
        # Patch embedding and unembedding for residual connection
        self.patch_embed = PatchEmbedding(patch_size=1, in_channels=dim, embed_dim=dim)
        self.patch_unembed = PatchUnembedding(patch_size=1, out_channels=dim, embed_dim=dim)
        
        # Convolutional layer
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)
    
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: Input features (B, L, C)
            H: Height
            W: Width
        """
        # Store input for residual connection
        residual = x
        
        # Apply Swin Transformer layers
        for layer in self.layers:
            x = layer(x, H, W)
        
        # Convert to image format for conv layer
        B, L, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.conv(x)
        x = x.flatten(2).transpose(1, 2)
        
        # Residual connection
        return x + residual


class SwinTransformerEncoder(nn.Module):
    """
    Swin Transformer Encoder with multiple RSTB blocks.
    """
    
    def __init__(self, img_size: int = 144, patch_size: int = 4, in_channels: int = 3,
                 embed_dim: int = 96, depths: list = [6, 6, 6, 6], num_heads: list = [3, 6, 12, 24],
                 window_size: int = 7, mlp_ratio: float = 4.0, qkv_bias: bool = True,
                 drop_path_rate: float = 0.1):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.num_layers = len(depths)
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(
            patch_size=patch_size, in_channels=in_channels, embed_dim=embed_dim
        )
        
        # Calculate patches resolution
        patches_resolution = [img_size // patch_size, img_size // patch_size]
        self.patches_resolution = patches_resolution
        
        # Build layers
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        
        for i_layer in range(self.num_layers):
            layer = ResidualSwinTransformerBlock(
                dim=embed_dim,
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                num_layers=depths[i_layer]
            )
            self.layers.append(layer)
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Patch unembedding
        self.patch_unembed = PatchUnembedding(
            patch_size=patch_size, out_channels=in_channels, embed_dim=embed_dim
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input image (B, C, H, W)
        Returns:
            Output features (B, C, H, W)
        """
        B, C, H, W = x.shape
        
        # Patch embedding
        x = self.patch_embed(x)
        
        # Apply RSTB layers
        for layer in self.layers:
            x = layer(x, H // self.patch_size, W // self.patch_size)
        
        x = self.norm(x)
        
        # Patch unembedding
        x = self.patch_unembed(x, H, W)
        
        return x


if __name__ == "__main__":
    # Test Swin Transformer components
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test parameters
    batch_size = 2
    img_size = 144
    in_channels = 3
    
    # Create test input
    x = torch.randn(batch_size, in_channels, img_size, img_size).to(device)
    
    print("Testing Swin Transformer Encoder...")
    print(f"Input shape: {x.shape}")
    
    # Create model
    model = SwinTransformerEncoder(
        img_size=img_size,
        patch_size=4,
        in_channels=in_channels,
        embed_dim=96,
        depths=[6, 6, 6, 6],
        num_heads=[3, 6, 12, 24],
        window_size=7
    ).to(device)
    
    # Forward pass
    with torch.no_grad():
        output = model(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    if output.shape == x.shape:
        print("✓ Swin Transformer test passed!")
    else:
        print("✗ Swin Transformer test failed!")
