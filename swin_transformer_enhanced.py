import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List
from einops import rearrange
import math


def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class PatchEmbedding(nn.Module):
    """Image to Patch Embedding - CPU optimized version."""
    
    def __init__(self, img_size=144, patch_size=4, in_chans=3, embed_dim=48):  # Reduced embed_dim
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = img_size // patch_size
        self.num_patches = self.patches_resolution ** 2
        
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)  # [B, embed_dim, H//patch_size, W//patch_size]
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        x = self.norm(x)
        return x


class PatchUnembedding(nn.Module):
    """Patch to Image Unembedding - CPU optimized version."""
    
    def __init__(self, img_size=144, patch_size=4, embed_dim=48, out_chans=3):  # Reduced embed_dim
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = img_size // patch_size
        self.num_patches = self.patches_resolution ** 2
        
        self.proj = nn.ConvTranspose2d(embed_dim, out_chans, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        B, L, C = x.shape
        H = W = int(math.sqrt(L))
        x = self.norm(x)
        x = x.transpose(1, 2).view(B, C, H, W)  # [B, embed_dim, H, W]
        x = self.proj(x)  # [B, out_chans, img_size, img_size]
        return x


def window_partition(x, window_size):
    """Partition into non-overlapping windows."""
    B, H, W, C = x.shape
    
    # Ensure window_size divides evenly into H and W
    if H % window_size != 0 or W % window_size != 0:
        # Pad the input to make it divisible
        pad_h = (window_size - H % window_size) % window_size
        pad_w = (window_size - W % window_size) % window_size
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        H, W = x.shape[1], x.shape[2]
    
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W, original_H=None, original_W=None):
    """Reverse window partition."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    
    # Crop back to original size if padding was applied
    if original_H is not None and original_W is not None:
        x = x[:, :original_H, :original_W, :]
    
    return x


class WindowAttentionWithOutput(nn.Module):
    """Window based multi-head self attention with attention output - CPU optimized."""
    
    def __init__(self, dim=48, window_size=7, num_heads=3, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        
        # Get pair-wise relative position index
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size * self.window_size, self.window_size * self.window_size, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        
        # Store attention weights for dynamic embedding
        attention_weights = attn.clone()
        
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x, attention_weights


class SwinTransformerLayerWithAttention(nn.Module):
    """Swin Transformer Layer with attention output - CPU optimized."""
    
    def __init__(self, dim=48, input_resolution=(36, 36), num_heads=3, window_size=7,
                 shift_size=0, mlp_ratio=2., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        # Adjust window size if it's larger than input resolution
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        
        # Further adjust window size to ensure it divides evenly
        H, W = self.input_resolution
        while H % self.window_size != 0 or W % self.window_size != 0:
            self.window_size -= 1
            if self.window_size < 1:
                self.window_size = 1
                break
        
        # Adjust shift size accordingly
        if self.shift_size >= self.window_size:
            self.shift_size = self.window_size // 2
        
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttentionWithOutput(
            dim, window_size=self.window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            act_layer(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop)
        )
        
        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size),
                       slice(-self.window_size, -self.shift_size),
                       slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                       slice(-self.window_size, -self.shift_size),
                       slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            
            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None
        
        self.register_buffer("attn_mask", attn_mask)
    
    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)
        
        # Store original dimensions
        original_H, original_W = H, W
        
        # Cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
        
        # Partition windows (this may add padding)
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        
        # Get the padded dimensions
        padded_H, padded_W = shifted_x.shape[1], shifted_x.shape[2]
        
        # W-MSA/SW-MSA
        attn_windows, attention_weights = self.attn(x_windows, mask=self.attn_mask)
        
        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, padded_H, padded_W, original_H, original_W)
        
        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)
        
        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        
        return x, attention_weights


class ResidualSwinTransformerBlockWithAttention(nn.Module):
    """Residual Swin Transformer Block with attention output - CPU optimized."""
    
    def __init__(self, dim=48, input_resolution=(36, 36), depth=2, num_heads=3,
                 window_size=7, mlp_ratio=2., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        
        # Build blocks
        self.blocks = nn.ModuleList([
            SwinTransformerLayerWithAttention(
                dim=dim, input_resolution=input_resolution,
                num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer)
            for i in range(depth)])
        
        # Patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None
        
        # Residual connection
        self.residual_conv = nn.Conv1d(dim, dim, kernel_size=1) if dim == dim else nn.Identity()
    
    def forward(self, x):
        attention_weights_list = []
        residual = x
        
        for blk in self.blocks:
            if self.use_checkpoint:
                x, attn_weights = torch.utils.checkpoint.checkpoint(blk, x)
            else:
                x, attn_weights = blk(x)
            attention_weights_list.append(attn_weights)
        
        # Residual connection
        x = x + residual
        
        if self.downsample is not None:
            x = self.downsample(x)
        
        return x, attention_weights_list


class SwinTransformerEncoderWithAttention(nn.Module):
    """Swin Transformer Encoder with attention output - CPU optimized."""
    
    def __init__(self, img_size=144, patch_size=4, in_chans=3, embed_dim=48,
                 depths=[2, 2, 2], num_heads=[3, 6, 12], window_size=7,
                 mlp_ratio=2., qkv_bias=True, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0.1, norm_layer=nn.LayerNorm, use_checkpoint=False):
        super().__init__()
        
        # Reduce complexity for CPU training
        self.embed_dim = embed_dim
        self.depths = depths
        self.num_heads = [min(h, embed_dim//16) for h in num_heads]  # Limit heads for CPU
        
        patches_resolution = img_size // patch_size
        self.patches_resolution = patches_resolution
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(
            img_size=img_size, patch_size=patch_size, 
            in_chans=in_chans, embed_dim=embed_dim)
        
        # Absolute position embedding
        self.absolute_pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # Stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        
        # Build layers
        self.layers = nn.ModuleList()
        for i_layer in range(len(depths)):
            layer = ResidualSwinTransformerBlockWithAttention(
                dim=embed_dim,
                input_resolution=(patches_resolution, patches_resolution),
                depth=depths[i_layer],
                num_heads=self.num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                use_checkpoint=use_checkpoint)
            self.layers.append(layer)
        
        self.norm = norm_layer(embed_dim)
        
        # Initialize weights
        nn.init.trunc_normal_(self.absolute_pos_embed, std=.02)
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        # Patch embedding
        x = self.patch_embed(x)
        
        # Add absolute position embedding
        x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        
        # Forward through layers
        all_attention_weights = []
        for layer in self.layers:
            x, attention_weights = layer(x)
            all_attention_weights.extend(attention_weights)
        
        x = self.norm(x)
        
        return x, all_attention_weights


def test_enhanced_swin_transformer():
    """Test function for enhanced Swin Transformer."""
    print("Testing Enhanced Swin Transformer with Attention Output...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create test input
    B, C, H, W = 2, 3, 144, 144
    x = torch.randn(B, C, H, W).to(device)
    
    # Initialize model with CPU-optimized parameters
    model = SwinTransformerEncoderWithAttention(
        img_size=144,
        patch_size=4,
        embed_dim=48,  # Reduced for CPU
        depths=[2, 2],  # Reduced depth
        num_heads=[3, 6],  # Reduced heads
        window_size=7,
        drop_path_rate=0.1
    ).to(device)
    
    # Forward pass
    with torch.no_grad():
        features, attention_weights = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output features shape: {features.shape}")
    print(f"Number of attention weight tensors: {len(attention_weights)}")
    if attention_weights:
        print(f"First attention weight shape: {attention_weights[0].shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("✓ Enhanced Swin Transformer test passed!")
    
    return model, features, attention_weights


if __name__ == "__main__":
    test_enhanced_swin_transformer()
