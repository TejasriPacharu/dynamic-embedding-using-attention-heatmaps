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
        img_size = len(img_flat)
        
        # Ensure chaotic sequence is long enough
        if len(chaotic_seq) < img_size:
            # Generate more sequence if needed
            additional_length = img_size - len(chaotic_seq) + 100  # Extra buffer
            additional_seq = self.generate_chaotic_sequence(additional_length)
            chaotic_seq = np.concatenate([chaotic_seq, additional_seq])
        
        # Generate indices by sorting chaotic sequence (use exact length)
        indices = np.argsort(chaotic_seq[:img_size])
        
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
        img_size = len(img_flat)
        
        # Ensure chaotic sequence is long enough
        if len(chaotic_seq) < img_size:
            # Generate more sequence if needed
            additional_length = img_size - len(chaotic_seq) + 100  # Extra buffer
            additional_seq = self.generate_chaotic_sequence(additional_length)
            chaotic_seq = np.concatenate([chaotic_seq, additional_seq])
        
        # Generate indices by sorting chaotic sequence (use exact length)
        indices = np.argsort(chaotic_seq[:img_size])
        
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
        
        # Get number of channels
        channels = img.shape[2] if len(img.shape) == 3 else 1
        
        # Encrypt upper left part
        img[:nw, :nh], seq_offset = self.recursion_encryption(
            img[:nw, :nh], nw, nh, chaotic_seq, seq_offset
        )
        current_size = nw * nh * channels
        if seq_offset + current_size <= len(chaotic_seq):
            img[:nw, :nh] = self.logistic_scramble_encryption(
                img[:nw, :nh], chaotic_seq[seq_offset:seq_offset + current_size]
            )
        seq_offset += current_size
        
        # Encrypt lower left part
        img[:nw, nh:height], seq_offset = self.recursion_encryption(
            img[:nw, nh:height], nw, height - nh, chaotic_seq, seq_offset
        )
        current_size = nw * (height - nh) * channels
        if seq_offset + current_size <= len(chaotic_seq):
            img[:nw, nh:height] = self.logistic_scramble_encryption(
                img[:nw, nh:height], chaotic_seq[seq_offset:seq_offset + current_size]
            )
        seq_offset += current_size
        
        # Encrypt upper right part
        img[nw:width, :nh], seq_offset = self.recursion_encryption(
            img[nw:width, :nh], width - nw, nh, chaotic_seq, seq_offset
        )
        current_size = (width - nw) * nh * channels
        if seq_offset + current_size <= len(chaotic_seq):
            img[nw:width, :nh] = self.logistic_scramble_encryption(
                img[nw:width, :nh], chaotic_seq[seq_offset:seq_offset + current_size]
            )
        seq_offset += current_size
        
        # Encrypt lower right part
        img[nw:width, nh:height], seq_offset = self.recursion_encryption(
            img[nw:width, nh:height], width - nw, height - nh, chaotic_seq, seq_offset
        )
        current_size = (width - nw) * (height - nh) * channels
        if seq_offset + current_size <= len(chaotic_seq):
            img[nw:width, nh:height] = self.logistic_scramble_encryption(
                img[nw:width, nh:height], chaotic_seq[seq_offset:seq_offset + current_size]
            )
        seq_offset += current_size
        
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
        
        # Get number of channels
        channels = img.shape[2] if len(img.shape) == 3 else 1
        
        # Decrypt in reverse order of encryption
        
        # Decrypt lower right part
        current_size = (width - nw) * (height - nh) * channels
        if seq_offset + current_size <= len(chaotic_seq):
            img[nw:width, nh:height] = self.logistic_scramble_decryption(
                img[nw:width, nh:height], chaotic_seq[seq_offset:seq_offset + current_size]
            )
        seq_offset += current_size
        img[nw:width, nh:height], seq_offset = self.recursion_decryption(
            img[nw:width, nh:height], width - nw, height - nh, chaotic_seq, seq_offset
        )
        
        # Decrypt upper right part
        current_size = (width - nw) * nh * channels
        if seq_offset + current_size <= len(chaotic_seq):
            img[nw:width, :nh] = self.logistic_scramble_decryption(
                img[nw:width, :nh], chaotic_seq[seq_offset:seq_offset + current_size]
            )
        seq_offset += current_size
        img[nw:width, :nh], seq_offset = self.recursion_decryption(
            img[nw:width, :nh], width - nw, nh, chaotic_seq, seq_offset
        )
        
        # Decrypt lower left part
        current_size = nw * (height - nh) * channels
        if seq_offset + current_size <= len(chaotic_seq):
            img[:nw, nh:height] = self.logistic_scramble_decryption(
                img[:nw, nh:height], chaotic_seq[seq_offset:seq_offset + current_size]
            )
        seq_offset += current_size
        img[:nw, nh:height], seq_offset = self.recursion_decryption(
            img[:nw, nh:height], nw, height - nh, chaotic_seq, seq_offset
        )
        
        # Decrypt upper left part
        current_size = nw * nh * channels
        if seq_offset + current_size <= len(chaotic_seq):
            img[:nw, :nh] = self.logistic_scramble_decryption(
                img[:nw, :nh], chaotic_seq[seq_offset:seq_offset + current_size]
            )
        seq_offset += current_size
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
            # Convert from (C, H, W) to (H, W, C) (detach from gradient computation)
            img = image.detach().cpu().numpy().transpose(1, 2, 0)
        else:
            # Handle both (H, W, C) and (C, H, W) numpy arrays
            if len(image.shape) == 3 and image.shape[0] in [1, 3]:
                img = image.transpose(1, 2, 0)
            else:
                img = image.copy()
        
        height, width = img.shape[:2]
        
        # Generate chaotic sequence with large buffer for recursive algorithm
        max_seq_length = width * height * img.shape[2] * 10  # 10x buffer for safety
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
            # Convert from (C, H, W) to (H, W, C) (detach from gradient computation)
            img = encrypted_image.detach().cpu().numpy().transpose(1, 2, 0)
        else:
            # Handle both (H, W, C) and (C, H, W) numpy arrays
            if len(encrypted_image.shape) == 3 and encrypted_image.shape[0] in [1, 3]:
                img = encrypted_image.transpose(1, 2, 0)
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
            # Convert to numpy (detach from gradient computation)
            img_np = images[b].detach().cpu().numpy().transpose(1, 2, 0)  # [H, W, C]
            
            # Generate sufficient chaotic sequence (much larger buffer for recursive algorithm)
            total_pixels = H * W * C
            # Recursive algorithm needs much more sequence due to multiple levels
            chaotic_seq = self.generate_chaotic_sequence(total_pixels * 10)  # 10x buffer
            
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
            # Convert to numpy (detach from gradient computation)
            img_np = images[b].detach().cpu().numpy().transpose(1, 2, 0)  # [H, W, C]
            
            # Generate same chaotic sequence (deterministic)
            total_pixels = H * W * C
            # Recursive algorithm needs much more sequence due to multiple levels
            chaotic_seq = self.generate_chaotic_sequence(total_pixels * 10)  # 10x buffer
            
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
    
    print("Testing Recursive Permutation...")
    
    # Test single image
    print("\n--- Testing Single Image ---")
    test_img = np.random.rand(144, 144, 3).astype(np.float32)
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
        print(" Single image test passed!")
    else:
        print(" Single image test failed!")
    
    # Test batch processing
    print("\n--- Testing Batch Processing ---")
    batch_size = 2
    test_batch = torch.rand(batch_size, 3, 144, 144)
    print(f"Original batch shape: {test_batch.shape}")
    
    # Encrypt batch
    encrypted_batch = rp.encrypt_batch(test_batch)
    print(f"Encrypted batch shape: {encrypted_batch.shape}")
    
    # Decrypt batch
    decrypted_batch = rp.decrypt_batch(encrypted_batch)
    print(f"Decrypted batch shape: {decrypted_batch.shape}")
    
    # Check if batch decryption is successful
    batch_mse = torch.mean((test_batch - decrypted_batch) ** 2).item()
    print(f"Batch MSE between original and decrypted: {batch_mse}")
    
    if batch_mse < 1e-10:
        print(" Batch processing test passed!")
    else:
        print(" Batch processing test failed!")
    
    print("\n--- Overall Test Results ---")
    if mse < 1e-10 and batch_mse < 1e-10:
        print(" All recursive permutation tests passed!")
    else:
        print(" Some tests failed!")
