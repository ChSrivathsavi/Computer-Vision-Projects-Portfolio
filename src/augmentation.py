"""
Image Augmentation Module for Computer Vision Projects
This module contains comprehensive image augmentation functions for data augmentation.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Union
import random
import matplotlib.pyplot as plt
from albumentations import (
    Compose, RandomRotate90, Flip, Transpose, ShiftScaleRotate,
    RandomBrightnessContrast, RandomGamma, GaussianBlur, MedianBlur,
    MotionBlur, GaussNoise, Cutout, CoarseDropout, GridDistortion,
    ElasticTransform, OpticalDistortion, HueSaturationValue,
    RGBShift, ChannelShuffle,CLAHE
)
from PIL import Image, ImageEnhance, ImageFilter


class ImageAugmentor:
    """Comprehensive image augmentation class for computer vision tasks."""
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize the augmentor.
        
        Args:
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    def rotate_image(self, image: np.ndarray, angle: float, 
                    keep_size: bool = True) -> np.ndarray:
        """
        Rotate image by specified angle.
        
        Args:
            image: Input image
            angle: Rotation angle in degrees
            keep_size: Whether to keep original image size
            
        Returns:
            Rotated image
        """
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        if keep_size:
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            return cv2.warpAffine(image, M, (w, h))
        else:
            # Calculate new bounding box
            radians = np.deg2rad(angle)
            sin = np.abs(np.sin(radians))
            cos = np.abs(np.cos(radians))
            new_w = int((h * sin) + (w * cos))
            new_h = int((h * cos) + (w * sin))
            
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            M[0, 2] += (new_w - w) // 2
            M[1, 2] += (new_h - h) // 2
            
            return cv2.warpAffine(image, M, (new_w, new_h))
    
    def flip_image(self, image: np.ndarray, direction: str = 'horizontal') -> np.ndarray:
        """
        Flip image in specified direction.
        
        Args:
            image: Input image
            direction: 'horizontal', 'vertical', or 'both'
            
        Returns:
            Flipped image
        """
        if direction == 'horizontal':
            return cv2.flip(image, 1)
        elif direction == 'vertical':
            return cv2.flip(image, 0)
        elif direction == 'both':
            return cv2.flip(image, -1)
        else:
            raise ValueError(f"Unknown flip direction: {direction}")
    
    def scale_image(self, image: np.ndarray, scale_factor: float,
                   interpolation: str = 'linear') -> np.ndarray:
        """
        Scale image by specified factor.
        
        Args:
            image: Input image
            scale_factor: Scaling factor (>1 for zoom in, <1 for zoom out)
            interpolation: Interpolation method
            
        Returns:
            Scaled image
        """
        interp_methods = {
            'linear': cv2.INTER_LINEAR,
            'cubic': cv2.INTER_CUBIC,
            'nearest': cv2.INTER_NEAREST,
            'area': cv2.INTER_AREA,
            'lanczos': cv2.INTER_LANCZOS4
        }
        
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale_factor), int(w * scale_factor)
        
        return cv2.resize(image, (new_w, new_h), interpolation=interp_methods[interpolation])
    
    def crop_image(self, image: np.ndarray, crop_params: Union[Tuple, float]) -> np.ndarray:
        """
        Crop image.
        
        Args:
            image: Input image
            crop_params: Either (x, y, w, h) tuple or percentage for center crop
            
        Returns:
            Cropped image
        """
        h, w = image.shape[:2]
        
        if isinstance(crop_params, tuple) and len(crop_params) == 4:
            x, y, crop_w, crop_h = crop_params
            return image[y:y+crop_h, x:x+crop_w]
        elif isinstance(crop_params, float):
            # Center crop
            crop_h, crop_w = int(h * crop_params), int(w * crop_params)
            start_x, start_y = (w - crop_w) // 2, (h - crop_h) // 2
            return image[start_y:start_y+crop_h, start_x:start_x+crop_w]
        else:
            raise ValueError("crop_params must be (x, y, w, h) tuple or float percentage")
    
    def adjust_brightness(self, image: np.ndarray, factor: float) -> np.ndarray:
        """
        Adjust image brightness.
        
        Args:
            image: Input image
            factor: Brightness factor (>1 for brighter, <1 for darker)
            
        Returns:
            Brightness adjusted image
        """
        return np.clip(image * factor, 0, 255).astype(np.uint8)
    
    def adjust_contrast(self, image: np.ndarray, factor: float) -> np.ndarray:
        """
        Adjust image contrast.
        
        Args:
            image: Input image
            factor: Contrast factor (>1 for more contrast, <1 for less)
            
        Returns:
            Contrast adjusted image
        """
        mean = image.mean()
        return np.clip((image - mean) * factor + mean, 0, 255).astype(np.uint8)
    
    def adjust_saturation(self, image: np.ndarray, factor: float) -> np.ndarray:
        """
        Adjust image saturation.
        
        Args:
            image: Input image (must be color)
            factor: Saturation factor (>1 for more saturation, <1 for less)
            
        Returns:
            Saturation adjusted image
        """
        if len(image.shape) != 3:
            raise ValueError("Saturation adjustment requires color image")
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    def add_noise(self, image: np.ndarray, noise_type: str = 'gaussian',
                 **kwargs) -> np.ndarray:
        """
        Add noise to image.
        
        Args:
            image: Input image
            noise_type: Type of noise ('gaussian', 'salt_pepper', 'poisson')
            **kwargs: Additional parameters for noise
            
        Returns:
            Noisy image
        """
        if noise_type == 'gaussian':
            mean = kwargs.get('mean', 0)
            std = kwargs.get('std', 25)
            noise = np.random.normal(mean, std, image.shape)
            return np.clip(image + noise, 0, 255).astype(np.uint8)
        
        elif noise_type == 'salt_pepper':
            prob = kwargs.get('prob', 0.05)
            noisy = image.copy()
            # Salt noise
            salt_coords = np.random.random(image.shape[:2]) < prob / 2
            noisy[salt_coords] = 255
            # Pepper noise
            pepper_coords = np.random.random(image.shape[:2]) < prob / 2
            noisy[pepper_coords] = 0
            return noisy
        
        elif noise_type == 'poisson':
            # Poisson noise
            noisy = np.random.poisson(image * 1.0) / 1.0
            return np.clip(noisy, 0, 255).astype(np.uint8)
        
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")
    
    def blur_image(self, image: np.ndarray, blur_type: str = 'gaussian',
                  **kwargs) -> np.ndarray:
        """
        Apply blur to image.
        
        Args:
            image: Input image
            blur_type: Type of blur ('gaussian', 'motion', 'median')
            **kwargs: Additional parameters for blur
            
        Returns:
            Blurred image
        """
        if blur_type == 'gaussian':
            kernel_size = kwargs.get('kernel_size', (5, 5))
            sigma = kwargs.get('sigma', 0)
            return cv2.GaussianBlur(image, kernel_size, sigma)
        
        elif blur_type == 'motion':
            kernel_size = kwargs.get('kernel_size', 15)
            angle = kwargs.get('angle', 0)
            
            # Create motion blur kernel
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
            kernel = kernel / kernel_size
            
            if angle != 0:
                M = cv2.getRotationMatrix2D((kernel_size/2, kernel_size/2), angle, 1)
                kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
            
            return cv2.filter2D(image, -1, kernel)
        
        elif blur_type == 'median':
            kernel_size = kwargs.get('kernel_size', 5)
            return cv2.medianBlur(image, kernel_size)
        
        else:
            raise ValueError(f"Unknown blur type: {blur_type}")
    
    def elastic_transform(self, image: np.ndarray, alpha: float = 1.0,
                         sigma: float = 50.0) -> np.ndarray:
        """
        Apply elastic transformation to image.
        
        Args:
            image: Input image
            alpha: Scaling factor
            sigma: Coefficient for Gaussian filter
            
        Returns:
            Elastically transformed image
        """
        from scipy.ndimage import gaussian_filter, map_coordinates
        
        if len(image.shape) == 3:
            shape = image.shape[:2]
        else:
            shape = image.shape
        
        # Generate random displacement fields
        dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma, mode="constant") * alpha
        dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma, mode="constant") * alpha
        
        # Create coordinate arrays
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
        
        if len(image.shape) == 3:
            distorted = np.zeros_like(image)
            for i in range(image.shape[2]):
                distorted[:, :, i] = map_coordinates(image[:, :, i], indices, order=1, mode='nearest').reshape(shape)
            return distorted
        else:
            return map_coordinates(image, indices, order=1, mode='nearest').reshape(shape)
    
    def random_erasing(self, image: np.ndarray, probability: float = 0.5,
                      scale: Tuple[float, float] = (0.02, 0.33),
                      ratio: Tuple[float, float] = (0.3, 3.3),
                      value: Optional[Union[float, str]] = None) -> np.ndarray:
        """
        Apply random erasing to image.
        
        Args:
            image: Input image
            probability: Probability of applying random erasing
            scale: Range of area to erase
            ratio: Range of aspect ratio
            value: Erasing value ('random' for random values)
            
        Returns:
            Image with random erasing
        """
        if np.random.random() > probability:
            return image
        
        h, w = image.shape[:2]
        target_area = np.random.uniform(*scale) * h * w
        aspect_ratio = np.random.uniform(*ratio)
        
        h_erase = int(round((target_area * aspect_ratio) ** 0.5))
        w_erase = int(round((target_area / aspect_ratio) ** 0.5))
        
        if h_erase < h and w_erase < w:
            x1 = np.random.randint(0, h - h_erase)
            y1 = np.random.randint(0, w - w_erase)
            
            if value == 'random':
                erase_value = np.random.randint(0, 256, image.shape[:2] + (() if len(image.shape) == 2 else (image.shape[2],)))
            elif value is None:
                erase_value = 0
            else:
                erase_value = value
            
            image[x1:x1+h_erase, y1:y1+w_erase] = erase_value
        
        return image
    
    def mixup(self, image1: np.ndarray, image2: np.ndarray, 
             alpha: float = 1.0) -> Tuple[np.ndarray, float]:
        """
        Apply mixup augmentation to two images.
        
        Args:
            image1: First image
            image2: Second image
            alpha: Beta distribution parameter
            
        Returns:
            Mixed image and mixing coefficient
        """
        if image1.shape != image2.shape:
            raise ValueError("Images must have the same shape")
        
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
        mixed_image = lam * image1 + (1 - lam) * image2
        
        return mixed_image.astype(np.uint8), lam
    
    def cutmix(self, image1: np.ndarray, image2: np.ndarray,
               alpha: float = 1.0) -> Tuple[np.ndarray, float, Tuple[int, int, int, int]]:
        """
        Apply cutmix augmentation to two images.
        
        Args:
            image1: First image
            image2: Second image
            alpha: Beta distribution parameter
            
        Returns:
            Mixed image, mixing coefficient, and bounding box
        """
        if image1.shape != image2.shape:
            raise ValueError("Images must have the same shape")
        
        h, w = image1.shape[:2]
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
        
        # Generate random bounding box
        cut_ratio = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_ratio)
        cut_h = int(h * cut_ratio)
        
        cx = np.random.randint(w)
        cy = np.random.randint(h)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)
        
        # Apply cutmix
        mixed_image = image1.copy()
        mixed_image[bby1:bby2, bbx1:bbx2] = image2[bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda based on actual patch size
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))
        
        return mixed_image, lam, (bbx1, bby1, bbx2, bby2)
    
    def create_augmentation_pipeline(self, augmentations: List[dict]) -> Compose:
        """
        Create an augmentation pipeline using albumentations.
        
        Args:
            augmentations: List of augmentation dictionaries
            
        Returns:
            Albumentations Compose object
        """
        transforms = []
        
        for aug in augmentations:
            aug_type = aug['type']
            params = aug.get('params', {})
            
            if aug_type == 'rotate':
                transforms.append(RandomRotate90(**params))
            elif aug_type == 'flip':
                transforms.append(Flip(**params))
            elif aug_type == 'transpose':
                transforms.append(Transpose(**params))
            elif aug_type == 'shift_scale_rotate':
                transforms.append(ShiftScaleRotate(**params))
            elif aug_type == 'brightness_contrast':
                transforms.append(RandomBrightnessContrast(**params))
            elif aug_type == 'gamma':
                transforms.append(RandomGamma(**params))
            elif aug_type == 'gaussian_blur':
                transforms.append(GaussianBlur(**params))
            elif aug_type == 'median_blur':
                transforms.append(MedianBlur(**params))
            elif aug_type == 'motion_blur':
                transforms.append(MotionBlur(**params))
            elif aug_type == 'gauss_noise':
                transforms.append(GaussNoise(**params))
            elif aug_type == 'cutout':
                transforms.append(Cutout(**params))
            elif aug_type == 'coarse_dropout':
                transforms.append(CoarseDropout(**params))
            elif aug_type == 'grid_distortion':
                transforms.append(GridDistortion(**params))
            elif aug_type == 'elastic_transform':
                transforms.append(ElasticTransform(**params))
            elif aug_type == 'optical_distortion':
                transforms.append(OpticalDistortion(**params))
            elif aug_type == 'hue_saturation_value':
                transforms.append(HueSaturationValue(**params))
            elif aug_type == 'rgb_shift':
                transforms.append(RGBShift(**params))
            elif aug_type == 'channel_shuffle':
                transforms.append(ChannelShuffle(**params))
            elif aug_type == 'clahe':
                transforms.append(CLAHE(**params))
            else:
                raise ValueError(f"Unknown augmentation type: {aug_type}")
        
        return Compose(transforms)
    
    def augment_image(self, image: np.ndarray, augmentations: List[dict]) -> np.ndarray:
        """
        Apply augmentations to a single image.
        
        Args:
            image: Input image
            augmentations: List of augmentation dictionaries
            
        Returns:
            Augmented image
        """
        pipeline = self.create_augmentation_pipeline(augmentations)
        return pipeline(image=image)['image']
    
    def batch_augment(self, images: List[np.ndarray], 
                     augmentations: List[dict]) -> List[np.ndarray]:
        """
        Apply augmentations to a batch of images.
        
        Args:
            images: List of input images
            augmentations: List of augmentation dictionaries
            
        Returns:
            List of augmented images
        """
        pipeline = self.create_augmentation_pipeline(augmentations)
        augmented_images = []
        
        for image in images:
            augmented = pipeline(image=image)['image']
            augmented_images.append(augmented)
        
        return augmented_images
    
    def generate_augmented_dataset(self, input_dir: str, output_dir: str,
                                 augmentations: List[dict], 
                                 multiplier: int = 5) -> List[str]:
        """
        Generate augmented dataset from input directory.
        
        Args:
            input_dir: Input directory path
            output_dir: Output directory path
            augmentations: List of augmentation dictionaries
            multiplier: Number of augmented versions per original image
            
        Returns:
            List of generated file paths
        """
        import os
        from pathlib import Path
        
        generated_files = []
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for ext in self.supported_formats:
            for img_file in input_path.glob(f'*{ext}'):
                image = cv2.imread(str(img_file))
                if image is None:
                    continue
                
                # Save original
                original_output = output_path / f"original_{img_file.name}"
                cv2.imwrite(str(original_output), image)
                generated_files.append(str(original_output))
                
                # Generate augmented versions
                for i in range(multiplier):
                    augmented = self.augment_image(image, augmentations)
                    aug_output = output_path / f"aug_{i}_{img_file.name}"
                    cv2.imwrite(str(aug_output), augmented)
                    generated_files.append(str(aug_output))
        
        return generated_files


def main():
    """Example usage of the ImageAugmentor class."""
    augmentor = ImageAugmentor(seed=42)
    
    # Example augmentation pipeline
    augmentations = [
        {'type': 'rotate', 'params': {}},
        {'type': 'flip', 'params': {}},
        {'type': 'brightness_contrast', 'params': {}},
        {'type': 'gaussian_blur', 'params': {'blur_limit': 3}},
        {'type': 'gauss_noise', 'params': {'var_limit': (10.0, 50.0)}}
    ]
    
    print("Image augmentation module loaded successfully!")
    print("Available methods:")
    print("- rotate_image: Rotate images by specified angles")
    print("- flip_image: Flip images horizontally/vertically")
    print("- scale_image: Scale images by specified factors")
    print("- crop_image: Crop images to specified regions")
    print("- adjust_brightness/contrast/saturation: Adjust image properties")
    print("- add_noise: Add various types of noise")
    print("- blur_image: Apply different blur effects")
    print("- elastic_transform: Apply elastic deformations")
    print("- random_erasing: Apply random erasing")
    print("- mixup/cutmix: Advanced mixing techniques")
    print("- create_augmentation_pipeline: Create complex augmentation pipelines")
    print("- batch_augment: Apply augmentations to batches")
    print("- generate_augmented_dataset: Generate augmented datasets")


if __name__ == "__main__":
    main()
