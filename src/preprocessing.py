"""
Image Preprocessing Module for Computer Vision Projects
This module contains comprehensive image preprocessing functions for various CV tasks.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Union
import matplotlib.pyplot as plt
from skimage import exposure, filters, morphology, restoration
from skimage.util import random_noise


class ImagePreprocessor:
    """Comprehensive image preprocessing class for computer vision tasks."""
    
    def __init__(self):
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    def load_image(self, image_path: str, color_mode: str = 'BGR') -> np.ndarray:
        """
        Load image from file path.
        
        Args:
            image_path: Path to the image file
            color_mode: 'BGR', 'RGB', or 'GRAY'
            
        Returns:
            Loaded image as numpy array
        """
        if color_mode == 'GRAY':
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        else:
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if color_mode == 'RGB':
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        return image
    
    def resize_image(self, image: np.ndarray, size: Tuple[int, int], 
                    interpolation: str = 'linear') -> np.ndarray:
        """
        Resize image to specified dimensions.
        
        Args:
            image: Input image
            size: Target size as (width, height)
            interpolation: Interpolation method
            
        Returns:
            Resized image
        """
        interp_methods = {
            'linear': cv2.INTER_LINEAR,
            'cubic': cv2.INTER_CUBIC,
            'nearest': cv2.INTER_NEAREST,
            'area': cv2.INTER_AREA,
            'lanczos': cv2.INTER_LANCZOS4
        }
        
        return cv2.resize(image, size, interpolation=interp_methods[interpolation])
    
    def normalize_image(self, image: np.ndarray, method: str = 'minmax') -> np.ndarray:
        """
        Normalize image pixel values.
        
        Args:
            image: Input image
            method: Normalization method ('minmax', 'zscore', 'l2')
            
        Returns:
            Normalized image
        """
        if method == 'minmax':
            return (image - image.min()) / (image.max() - image.min())
        elif method == 'zscore':
            return (image - image.mean()) / image.std()
        elif method == 'l2':
            norm = np.linalg.norm(image)
            return image / norm if norm > 0 else image
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def denoise_image(self, image: np.ndarray, method: str = 'gaussian') -> np.ndarray:
        """
        Apply denoising to image.
        
        Args:
            image: Input image
            method: Denoising method ('gaussian', 'bilateral', 'nlmeans', 'median')
            
        Returns:
            Denoised image
        """
        if method == 'gaussian':
            return cv2.GaussianBlur(image, (5, 5), 0)
        elif method == 'bilateral':
            return cv2.bilateralFilter(image, 9, 75, 75)
        elif method == 'nlmeans':
            if len(image.shape) == 3:
                return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
            else:
                return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
        elif method == 'median':
            return cv2.medianBlur(image, 5)
        else:
            raise ValueError(f"Unknown denoising method: {method}")
    
    def enhance_contrast(self, image: np.ndarray, method: str = 'clahe') -> np.ndarray:
        """
        Enhance image contrast.
        
        Args:
            image: Input image
            method: Enhancement method ('clahe', 'histogram_eq', 'gamma')
            
        Returns:
            Contrast enhanced image
        """
        if method == 'clahe':
            if len(image.shape) == 3:
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                lab[:,:,0] = clahe.apply(lab[:,:,0])
                return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                return clahe.apply(image)
        elif method == 'histogram_eq':
            if len(image.shape) == 3:
                yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
                yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
                return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
            else:
                return cv2.equalizeHist(image)
        elif method == 'gamma':
            gamma = 1.2
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 
                            for i in np.arange(0, 256)]).astype("uint8")
            return cv2.LUT(image, table)
        else:
            raise ValueError(f"Unknown contrast enhancement method: {method}")
    
    def sharpen_image(self, image: np.ndarray, method: str = 'unsharp_mask') -> np.ndarray:
        """
        Apply image sharpening.
        
        Args:
            image: Input image
            method: Sharpening method ('unsharp_mask', 'laplacian', 'highpass')
            
        Returns:
            Sharpened image
        """
        if method == 'unsharp_mask':
            gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
            return cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
        elif method == 'laplacian':
            laplacian = cv2.Laplacian(image, cv2.CV_64F)
            return cv2.convertScaleAbs(image - laplacian)
        elif method == 'highpass':
            kernel = np.array([[-1, -1, -1],
                             [-1,  9, -1],
                             [-1, -1, -1]])
            return cv2.filter2D(image, -1, kernel)
        else:
            raise ValueError(f"Unknown sharpening method: {method}")
    
    def remove_artifacts(self, image: np.ndarray, method: str = 'morphology') -> np.ndarray:
        """
        Remove artifacts from image.
        
        Args:
            image: Input image
            method: Artifact removal method ('morphology', 'inpaint')
            
        Returns:
            Cleaned image
        """
        if method == 'morphology':
            kernel = np.ones((3,3), np.uint8)
            opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
            return closed
        elif method == 'inpaint':
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
            return cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
        else:
            raise ValueError(f"Unknown artifact removal method: {method}")
    
    def edge_detection(self, image: np.ndarray, method: str = 'canny') -> np.ndarray:
        """
        Apply edge detection.
        
        Args:
            image: Input image
            method: Edge detection method ('canny', 'sobel', 'laplacian')
            
        Returns:
            Edge map
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        if method == 'canny':
            return cv2.Canny(gray, 50, 150)
        elif method == 'sobel':
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            return np.sqrt(sobelx**2 + sobely**2).astype(np.uint8)
        elif method == 'laplacian':
            return cv2.Laplacian(gray, cv2.CV_8U)
        else:
            raise ValueError(f"Unknown edge detection method: {method}")
    
    def preprocess_pipeline(self, image_path: str, output_path: str, 
                          operations: List[dict]) -> np.ndarray:
        """
        Apply a series of preprocessing operations.
        
        Args:
            image_path: Input image path
            output_path: Output image path
            operations: List of operation dictionaries
            
        Returns:
            Processed image
        """
        image = self.load_image(image_path)
        
        for op in operations:
            method = op['method']
            params = op.get('params', {})
            
            if method == 'resize':
                image = self.resize_image(image, **params)
            elif method == 'normalize':
                image = self.normalize_image(image, **params)
            elif method == 'denoise':
                image = self.denoise_image(image, **params)
            elif method == 'enhance_contrast':
                image = self.enhance_contrast(image, **params)
            elif method == 'sharpen':
                image = self.sharpen_image(image, **params)
            elif method == 'remove_artifacts':
                image = self.remove_artifacts(image, **params)
            elif method == 'edge_detection':
                image = self.edge_detection(image, **params)
            else:
                raise ValueError(f"Unknown operation: {method}")
        
        # Save processed image
        cv2.imwrite(output_path, image)
        return image
    
    def batch_preprocess(self, input_dir: str, output_dir: str, 
                        operations: List[dict]) -> List[str]:
        """
        Apply preprocessing to all images in a directory.
        
        Args:
            input_dir: Input directory path
            output_dir: Output directory path
            operations: List of operation dictionaries
            
        Returns:
            List of processed file paths
        """
        import os
        from pathlib import Path
        
        processed_files = []
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for ext in self.supported_formats:
            for img_file in input_path.glob(f'*{ext}'):
                output_file = output_path / img_file.name
                try:
                    self.preprocess_pipeline(str(img_file), str(output_file), operations)
                    processed_files.append(str(output_file))
                except Exception as e:
                    print(f"Error processing {img_file}: {e}")
        
        return processed_files


def main():
    """Example usage of the ImagePreprocessor class."""
    preprocessor = ImagePreprocessor()
    
    # Example preprocessing pipeline
    operations = [
        {'method': 'resize', 'params': {'size': (512, 512)}},
        {'method': 'denoise', 'params': {'method': 'bilateral'}},
        {'method': 'enhance_contrast', 'params': {'method': 'clahe'}},
        {'method': 'sharpen', 'params': {'method': 'unsharp_mask'}}
    ]
    
    print("Image preprocessing module loaded successfully!")
    print("Available methods:")
    print("- resize_image: Resize images to specified dimensions")
    print("- normalize_image: Normalize pixel values")
    print("- denoise_image: Remove noise using various filters")
    print("- enhance_contrast: Improve image contrast")
    print("- sharpen_image: Apply sharpening filters")
    print("- remove_artifacts: Remove unwanted artifacts")
    print("- edge_detection: Detect edges using various algorithms")
    print("- preprocess_pipeline: Apply multiple operations in sequence")
    print("- batch_preprocess: Process multiple images")


if __name__ == "__main__":
    main()
