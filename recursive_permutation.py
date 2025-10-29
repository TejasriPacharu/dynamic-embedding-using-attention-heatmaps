import numpy as np
import torch
from typing import Tuple, Union


class RecursivePermutation:
    """
    Recursive Permutation encryption/decryption using logistic chaotic system.
    Based on the TRPSteg paper implementation.
    """
    
    def __init__(self, x0: float = 0.51, lambda_param: float = 3.7):
        """
        Initialize recursive permutation with logistic map parameters.
        
        Args:
            x0: Initial value in range [0, 1]
            lambda_param: Positive parameter in range (0, 4)
        """
        self.x0 = x0
        self.lambda_param = lambda_param
    
    def generate_chaotic_sequence(self, length: int) -> np.ndarray:
        """
        Generate chaotic sequence using logistic map.
        
        Args:
            length: Length of sequence to generate
            
        Returns:
            Generated chaotic sequence
        """
        sequence = np.zeros(length)
        x = self.x0
        
        for i in range(length):
            x = self.lambda_param * x * (1 - x)
            sequence[i] = x
            
        return sequence
    
    def logistic_scramble_encryption(self, img: np.ndarray, chaotic_seq: np.ndarray) -> np.ndarray:
        """
        Perform logistic scramble encryption on image using chaotic sequence.
        
        Args:
            img: Input image array
            chaotic_seq: Chaotic sequence for scrambling
            
        Returns:
            Encrypted image array
        """
        # Get original shape
        original_shape = img.shape
        
        # Flatten image to 1D
        img_flat = img.flatten()
        
        # Generate indices by sorting chaotic sequence
        indices = np.argsort(chaotic_seq[:len(img_flat)])
        
        # Scramble the image using sorted indices
        scrambled_img = img_flat[indices]
        
        # Reshape back to original shape
        return scrambled_img.reshape(original_shape)
    
    def logistic_scramble_decryption(self, img: np.ndarray, chaotic_seq: np.ndarray) -> np.ndarray:
        """
        Perform logistic scramble decryption (inverse of encryption).
        
        Args:
            img: Encrypted image array
            chaotic_seq: Chaotic sequence used for encryption
            
        Returns:
            Decrypted image array
        """
        # Get original shape
        original_shape = img.shape
        
        # Flatten image to 1D
        img_flat = img.flatten()
        
        # Generate indices by sorting chaotic sequence
        indices = np.argsort(chaotic_seq[:len(img_flat)])
        
        # Create inverse permutation
        inverse_indices = np.argsort(indices)
        
        # Descramble the image using inverse indices
        descrambled_img = img_flat[inverse_indices]
        
        # Reshape back to original shape
        return descrambled_img.reshape(original_shape)
    
    def recursion_encryption(self, img: np.ndarray, width: int, height: int, 
                           chaotic_seq: np.ndarray, seq_offset: int = 0) -> Tuple[np.ndarray, int]:
        """
        Recursive encryption algorithm as described in Algorithm 1.
        
        Args:
            img: Image to encrypt
            width: Width of current image region
            height: Height of current image region
            chaotic_seq: Generated chaotic sequence
            seq_offset: Current offset in chaotic sequence
            
        Returns:
            Encrypted image and updated sequence offset
        """
        nw = width // 2
        nh = height // 2
        
        if nw < 1 or nh < 1:
            return img, seq_offset
        
        # Calculate required sequence length for current level
        current_pixels = width * height * img.shape[2] if len(img.shape) == 3 else width * height
        
        # Encrypt upper left part
        img[:nw, :nh], seq_offset = self.recursion_encryption(
            img[:nw, :nh], nw, nh, chaotic_seq, seq_offset
        )
        img[:nw, :nh] = self.logistic_scramble_encryption(
            img[:nw, :nh], chaotic_seq[seq_offset:seq_offset + nw * nh * img.shape[2]]
        )
        seq_offset += nw * nh * img.shape[2]
        
        # Encrypt lower left part
        img[:nw, nh:height], seq_offset = self.recursion_encryption(
            img[:nw, nh:height], nw, height - nh, chaotic_seq, seq_offset
        )
        img[:nw, nh:height] = self.logistic_scramble_encryption(
            img[:nw, nh:height], chaotic_seq[seq_offset:seq_offset + nw * (height - nh) * img.shape[2]]
        )
        seq_offset += nw * (height - nh) * img.shape[2]
        
        # Encrypt upper right part
        img[nw:width, :nh], seq_offset = self.recursion_encryption(
            img[nw:width, :nh], width - nw, nh, chaotic_seq, seq_offset
        )
        img[nw:width, :nh] = self.logistic_scramble_encryption(
            img[nw:width, :nh], chaotic_seq[seq_offset:seq_offset + (width - nw) * nh * img.shape[2]]
        )
        seq_offset += (width - nw) * nh * img.shape[2]
        
        # Encrypt lower right part
        img[nw:width, nh:height], seq_offset = self.recursion_encryption(
            img[nw:width, nh:height], width - nw, height - nh, chaotic_seq, seq_offset
        )
        img[nw:width, nh:height] = self.logistic_scramble_encryption(
            img[nw:width, nh:height], 
            chaotic_seq[seq_offset:seq_offset + (width - nw) * (height - nh) * img.shape[2]]
        )
        seq_offset += (width - nw) * (height - nh) * img.shape[2]
        
        # Encrypt entire image
        img = self.logistic_scramble_encryption(
            img, chaotic_seq[seq_offset:seq_offset + current_pixels]
        )
        seq_offset += current_pixels
        
        return img, seq_offset
    
    def recursion_decryption(self, img: np.ndarray, width: int, height: int,
                           chaotic_seq: np.ndarray, seq_offset: int = 0) -> Tuple[np.ndarray, int]:
        """
        Recursive decryption algorithm (inverse of encryption).
        
        Args:
            img: Image to decrypt
            width: Width of current image region
            height: Height of current image region
            chaotic_seq: Generated chaotic sequence (same as encryption)
            seq_offset: Current offset in chaotic sequence
            
        Returns:
            Decrypted image and updated sequence offset
        """
        nw = width // 2
        nh = height // 2
        
        if nw < 1 or nh < 1:
            return img, seq_offset
        
        # Calculate required sequence length for current level
        current_pixels = width * height * img.shape[2] if len(img.shape) == 3 else width * height
        
        # Decrypt entire image first (reverse order of encryption)
        img = self.logistic_scramble_decryption(
            img, chaotic_seq[seq_offset:seq_offset + current_pixels]
        )
        seq_offset += current_pixels
        
        # Decrypt lower right part
        img[nw:width, nh:height] = self.logistic_scramble_decryption(
            img[nw:width, nh:height], 
            chaotic_seq[seq_offset:seq_offset + (width - nw) * (height - nh) * img.shape[2]]
        )
        seq_offset += (width - nw) * (height - nh) * img.shape[2]
        img[nw:width, nh:height], seq_offset = self.recursion_decryption(
            img[nw:width, nh:height], width - nw, height - nh, chaotic_seq, seq_offset
        )
        
        # Decrypt upper right part
        img[nw:width, :nh] = self.logistic_scramble_decryption(
            img[nw:width, :nh], chaotic_seq[seq_offset:seq_offset + (width - nw) * nh * img.shape[2]]
        )
        seq_offset += (width - nw) * nh * img.shape[2]
        img[nw:width, :nh], seq_offset = self.recursion_decryption(
            img[nw:width, :nh], width - nw, nh, chaotic_seq, seq_offset
        )
        
        # Decrypt lower left part
        img[:nw, nh:height] = self.logistic_scramble_decryption(
            img[:nw, nh:height], chaotic_seq[seq_offset:seq_offset + nw * (height - nh) * img.shape[2]]
        )
        seq_offset += nw * (height - nh) * img.shape[2]
        img[:nw, nh:height], seq_offset = self.recursion_decryption(
            img[:nw, nh:height], nw, height - nh, chaotic_seq, seq_offset
        )
        
        # Decrypt upper left part
        img[:nw, :nh] = self.logistic_scramble_decryption(
            img[:nw, :nh], chaotic_seq[seq_offset:seq_offset + nw * nh * img.shape[2]]
        )
        seq_offset += nw * nh * img.shape[2]
        img[:nw, :nh], seq_offset = self.recursion_decryption(
            img[:nw, :nh], nw, nh, chaotic_seq, seq_offset
        )
        
        return img, seq_offset
    
    def encrypt_image(self, image: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """
        Encrypt an image using recursive permutation.
        
        Args:
            image: Input image (H, W, C) or (C, H, W)
            
        Returns:
            Encrypted image
        """
        is_torch = isinstance(image, torch.Tensor)
        
        if is_torch:
            img = image.detach().cpu().numpy()
            if len(img.shape) == 3 and img.shape[0] == 3:  # (C, H, W) -> (H, W, C)
                img = img.transpose(1, 2, 0)
        else:
            img = image.copy()
        
        height, width = img.shape[:2]
        
        # Generate chaotic sequence (estimate required length)
        max_seq_length = width * height * img.shape[2] * 10  # Overestimate for safety
        chaotic_seq = self.generate_chaotic_sequence(max_seq_length)
        
        # Perform recursive encryption
        encrypted_img, _ = self.recursion_encryption(img, width, height, chaotic_seq)
        
        if is_torch:
            encrypted_img = torch.from_numpy(encrypted_img.transpose(2, 0, 1)).float()
            
        return encrypted_img
    
    def decrypt_image(self, encrypted_image: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """
        Decrypt an image using recursive permutation.
        
        Args:
            encrypted_image: Encrypted image (H, W, C) or (C, H, W)
            
        Returns:
            Decrypted image
        """
        is_torch = isinstance(encrypted_image, torch.Tensor)
        
        if is_torch:
            img = encrypted_image.detach().cpu().numpy()
            if len(img.shape) == 3 and img.shape[0] == 3:  # (C, H, W) -> (H, W, C)
                img = img.transpose(1, 2, 0)
        else:
            img = encrypted_image.copy()
        
        height, width = img.shape[:2]
        
        # Generate same chaotic sequence as encryption
        max_seq_length = width * height * img.shape[2] * 10  # Same as encryption
        chaotic_seq = self.generate_chaotic_sequence(max_seq_length)
        
        # Perform recursive decryption
        decrypted_img, _ = self.recursion_decryption(img, width, height, chaotic_seq)
        
        if is_torch:
            decrypted_img = torch.from_numpy(decrypted_img.transpose(2, 0, 1)).float()
            
        return decrypted_img
    
    def encrypt_batch(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encrypt a batch of images using recursive permutation.
        
        Args:
            images: Batch of images [B, C, H, W]
            
        Returns:
            Encrypted batch of images
        """
        B, C, H, W = images.shape
        encrypted_images = torch.zeros_like(images)
        
        for b in range(B):
            # Convert to numpy
            img_np = images[b].cpu().numpy().transpose(1, 2, 0)  # [H, W, C]
            
            # Generate chaotic sequence
            total_pixels = H * W * C
            chaotic_seq = self.generate_chaotic_sequence(total_pixels * 2)  # Extra length for safety
            
            # Encrypt using recursive algorithm
            encrypted_img, _ = self.recursion_encryption(
                img_np.copy(), H, W, chaotic_seq, seq_offset=0
            )
            
            # Convert back to tensor
            encrypted_tensor = torch.from_numpy(encrypted_img.transpose(2, 0, 1)).float()
            encrypted_images[b] = encrypted_tensor.to(images.device)
        
        return encrypted_images
    
    def decrypt_batch(self, images: torch.Tensor) -> torch.Tensor:
        """
        Decrypt a batch of images using recursive permutation.
        
        Args:
            images: Batch of encrypted images [B, C, H, W]
            
        Returns:
            Decrypted batch of images
        """
        B, C, H, W = images.shape
        decrypted_images = torch.zeros_like(images)
        
        for b in range(B):
            # Convert to numpy
            img_np = images[b].cpu().numpy().transpose(1, 2, 0)  # [H, W, C]
            
            # Generate same chaotic sequence (deterministic)
            total_pixels = H * W * C
            chaotic_seq = self.generate_chaotic_sequence(total_pixels * 2)  # Extra length for safety
            
            # Decrypt using recursive algorithm
            decrypted_img, _ = self.recursion_decryption(
                img_np.copy(), H, W, chaotic_seq, seq_offset=0
            )
            
            # Convert back to tensor
            decrypted_tensor = torch.from_numpy(decrypted_img.transpose(2, 0, 1)).float()
            decrypted_images[b] = decrypted_tensor.to(images.device)
        
        return decrypted_images


if __name__ == "__main__":
    # Test the recursive permutation
    rp = RecursivePermutation()
    
    # Create a test image
    test_img = np.random.rand(144, 144, 3).astype(np.float32)
    
    print("Testing Recursive Permutation...")
    print(f"Original image shape: {test_img.shape}")
    
    # Encrypt
    encrypted = rp.encrypt_image(test_img)
    print(f"Encrypted image shape: {encrypted.shape}")
    
    # Decrypt
    decrypted = rp.decrypt_image(encrypted)
    print(f"Decrypted image shape: {decrypted.shape}")
    
    # Check if decryption is successful
    mse = np.mean((test_img - decrypted) ** 2)
    print(f"MSE between original and decrypted: {mse}")
    
    if mse < 1e-10:
        print("✓ Recursive permutation test passed!")
    else:
        print("✗ Recursive permutation test failed!")
