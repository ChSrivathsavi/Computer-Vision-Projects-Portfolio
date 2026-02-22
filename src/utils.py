"""
Utility Functions for Computer Vision Projects
This module contains comprehensive utility functions for various CV tasks.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Optional, Union, Dict, Any
import json
import pickle
import os
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import logging
from datetime import datetime
import hashlib
import base64


class ImageUtils:
    """Utility class for image operations."""
    
    @staticmethod
    def load_image(image_path: str, color_mode: str = 'BGR') -> np.ndarray:
        """
        Load image from file path.
        
        Args:
            image_path: Path to the image file
            color_mode: 'BGR', 'RGB', or 'GRAY'
            
        Returns:
            Loaded image as numpy array
        """
        if color_mode == 'GRAY':
            return cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        elif color_mode == 'RGB':
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            return cv2.imread(image_path, cv2.IMREAD_COLOR)
    
    @staticmethod
    def save_image(image: np.ndarray, output_path: str, 
                   quality: int = 95) -> bool:
        """
        Save image to file.
        
        Args:
            image: Image to save
            output_path: Output file path
            quality: JPEG quality (1-100)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if output_path.lower().endswith('.jpg') or output_path.lower().endswith('.jpeg'):
                cv2.imwrite(output_path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            elif output_path.lower().endswith('.png'):
                cv2.imwrite(output_path, image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            else:
                cv2.imwrite(output_path, image)
            return True
        except Exception as e:
            print(f"Error saving image: {e}")
            return False
    
    @staticmethod
    def get_image_info(image: np.ndarray) -> Dict[str, Any]:
        """
        Get comprehensive image information.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with image information
        """
        info = {
            'shape': image.shape,
            'dtype': image.dtype,
            'size': image.size,
            'min_value': image.min(),
            'max_value': image.max(),
            'mean_value': image.mean(),
            'std_value': image.std()
        }
        
        if len(image.shape) == 3:
            info['channels'] = image.shape[2]
            info['color_space'] = 'BGR' if image.shape[2] == 3 else 'Unknown'
        else:
            info['channels'] = 1
            info['color_space'] = 'Grayscale'
        
        return info
    
    @staticmethod
    def resize_with_aspect_ratio(image: np.ndarray, target_size: Tuple[int, int],
                                pad_color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
        """
        Resize image while maintaining aspect ratio.
        
        Args:
            image: Input image
            target_size: Target size (width, height)
            pad_color: Padding color
            
        Returns:
            Resized image with padding
        """
        h, w = image.shape[:2]
        target_w, target_h = target_size
        
        # Calculate scaling factor
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h))
        
        # Create padded image
        if len(image.shape) == 3:
            padded = np.full((target_h, target_w, 3), pad_color, dtype=image.dtype)
        else:
            padded = np.full((target_h, target_w), pad_color[0], dtype=image.dtype)
        
        # Calculate padding
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
        
        # Place resized image in center
        if len(image.shape) == 3:
            padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
        else:
            padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
        
        return padded
    
    @staticmethod
    def create_image_grid(images: List[np.ndarray], grid_size: Tuple[int, int],
                         spacing: int = 5, background_color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        """
        Create a grid of images.
        
        Args:
            images: List of images to arrange in grid
            grid_size: Grid size (rows, cols)
            spacing: Spacing between images
            background_color: Background color for spacing
            
        Returns:
            Grid image
        """
        rows, cols = grid_size
        if len(images) > rows * cols:
            images = images[:rows * cols]
        
        # Get image dimensions (assume all images have same size)
        if images:
            img_h, img_w = images[0].shape[:2]
        else:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Calculate grid dimensions
        grid_w = cols * img_w + (cols - 1) * spacing
        grid_h = rows * img_h + (rows - 1) * spacing
        
        # Create grid background
        if len(images[0].shape) == 3:
            grid = np.full((grid_h, grid_w, 3), background_color, dtype=np.uint8)
        else:
            grid = np.full((grid_h, grid_w), background_color[0], dtype=np.uint8)
        
        # Place images in grid
        for i, image in enumerate(images):
            row = i // cols
            col = i % cols
            
            y_start = row * (img_h + spacing)
            x_start = col * (img_w + spacing)
            
            if len(image.shape) == 3:
                grid[y_start:y_start+img_h, x_start:x_start+img_w] = image
            else:
                grid[y_start:y_start+img_h, x_start:x_start+img_w] = image
        
        return grid


class VisualizationUtils:
    """Utility class for visualization."""
    
    @staticmethod
    def plot_image_comparison(images: List[np.ndarray], titles: List[str],
                            figsize: Tuple[int, int] = (15, 5),
                            cmap: str = 'gray') -> None:
        """
        Plot multiple images for comparison.
        
        Args:
            images: List of images to plot
            titles: List of titles for images
            figsize: Figure size
            cmap: Colormap for grayscale images
        """
        n_images = len(images)
        fig, axes = plt.subplots(1, n_images, figsize=figsize)
        
        if n_images == 1:
            axes = [axes]
        
        for i, (image, title) in enumerate(zip(images, titles)):
            if len(image.shape) == 3:
                axes[i].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            else:
                axes[i].imshow(image, cmap=cmap)
            axes[i].set_title(title)
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_histogram(image: np.ndarray, bins: int = 256,
                      figsize: Tuple[int, int] = (10, 4)) -> None:
        """
        Plot histogram of image pixel values.
        
        Args:
            image: Input image
            bins: Number of histogram bins
            figsize: Figure size
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Display image
        if len(image.shape) == 3:
            axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            axes[0].imshow(image, cmap='gray')
        axes[0].set_title('Image')
        axes[0].axis('off')
        
        # Plot histogram
        if len(image.shape) == 3:
            colors = ['b', 'g', 'r']
            for i, color in enumerate(colors):
                hist = cv2.calcHist([image], [i], None, [bins], [0, 256])
                axes[1].plot(hist, color=color, alpha=0.7)
        else:
            hist = cv2.calcHist([image], [0], None, [bins], [0, 256])
            axes[1].plot(hist, color='gray')
        
        axes[1].set_title('Histogram')
        axes[1].set_xlabel('Pixel Value')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_detections(image: np.ndarray, detections: List[Dict[str, Any]],
                       class_names: Optional[List[str]] = None,
                       figsize: Tuple[int, int] = (12, 8)) -> None:
        """
        Plot image with detection bounding boxes.
        
        Args:
            image: Input image
            detections: List of detection dictionaries
            class_names: List of class names
            figsize: Figure size
        """
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        # Display image
        if len(image.shape) == 3:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(image, cmap='gray')
        
        # Draw bounding boxes
        for detection in detections:
            bbox = detection['bbox']
            confidence = detection.get('confidence', 1.0)
            class_id = detection.get('class_id', 0)
            class_name = detection.get('class_name', f'Class {class_id}')
            
            # Draw rectangle
            rect = plt.Rectangle((bbox[0], bbox[1]), bbox[2]-bbox[0], bbox[3]-bbox[1],
                               fill=False, edgecolor='red', linewidth=2)
            ax.add_patch(rect)
            
            # Add label
            label = f'{class_name}: {confidence:.2f}'
            ax.text(bbox[0], bbox[1]-5, label, fontsize=10, color='red',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
        
        ax.axis('off')
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_segmentation_mask(image: np.ndarray, mask: np.ndarray,
                              alpha: float = 0.5, figsize: Tuple[int, int] = (12, 8)) -> None:
        """
        Plot image with segmentation mask overlay.
        
        Args:
            image: Input image
            mask: Segmentation mask
            alpha: Transparency for mask overlay
            figsize: Figure size
        """
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Original image
        if len(image.shape) == 3:
            axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            axes[0].imshow(image, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Segmentation mask
        axes[1].imshow(mask, cmap='jet')
        axes[1].set_title('Segmentation Mask')
        axes[1].axis('off')
        
        # Overlay
        if len(image.shape) == 3:
            axes[2].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            axes[2].imshow(image, cmap='gray')
        axes[2].imshow(mask, cmap='jet', alpha=alpha)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()


class MetricsUtils:
    """Utility class for computing various metrics."""
    
    @staticmethod
    def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
        """
        Calculate Peak Signal-to-Noise Ratio (PSNR).
        
        Args:
            img1: First image
            img2: Second image
            
        Returns:
            PSNR value
        """
        mse = np.mean((img1 - img2) ** 2)
        if mse == 0:
            return float('inf')
        
        max_pixel = 255.0
        psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
        return psnr
    
    @staticmethod
    def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
        """
        Calculate Structural Similarity Index (SSIM).
        
        Args:
            img1: First image
            img2: Second image
            
        Returns:
            SSIM value
        """
        from skimage.metrics import structural_similarity as ssim
        
        if len(img1.shape) == 3:
            return ssim(img1, img2, multichannel=True, channel_axis=2)
        else:
            return ssim(img1, img2)
    
    @staticmethod
    def calculate_iou(box1: List[int], box2: List[int]) -> float:
        """
        Calculate Intersection over Union (IoU) for two bounding boxes.
        
        Args:
            box1: First bounding box [x1, y1, x2, y2]
            box2: Second bounding box [x1, y1, x2, y2]
            
        Returns:
            IoU value
        """
        # Calculate intersection
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # Calculate union
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def calculate_map(detections: List[List[Dict[str, Any]]],
                    ground_truths: List[List[Dict[str, Any]]],
                    iou_threshold: float = 0.5,
                    num_classes: int = 80) -> float:
        """
        Calculate Mean Average Precision (mAP).
        
        Args:
            detections: List of detection results per image
            ground_truths: List of ground truth annotations per image
            iou_threshold: IoU threshold for true positives
            num_classes: Number of classes
            
        Returns:
            mAP value
        """
        aps = []
        
        for class_id in range(num_classes):
            # Collect all detections and ground truths for this class
            class_detections = []
            class_ground_truths = []
            
            for img_idx, (img_dets, img_gts) in enumerate(zip(detections, ground_truths)):
                for det in img_dets:
                    if det.get('class_id', 0) == class_id:
                        class_detections.append({
                            'image_id': img_idx,
                            'bbox': det['bbox'],
                            'confidence': det['confidence']
                        })
                
                for gt in img_gts:
                    if gt.get('class_id', 0) == class_id:
                        class_ground_truths.append({
                            'image_id': img_idx,
                            'bbox': gt['bbox']
                        })
            
            if not class_detections or not class_ground_truths:
                continue
            
            # Sort detections by confidence
            class_detections.sort(key=lambda x: x['confidence'], reverse=True)
            
            # Calculate precision and recall
            tp = np.zeros(len(class_detections))
            fp = np.zeros(len(class_detections))
            
            for det_idx, det in enumerate(class_detections):
                img_id = det['image_id']
                det_bbox = det['bbox']
                
                # Find matching ground truth
                matched = False
                for gt in class_ground_truths:
                    if gt['image_id'] == img_id:
                        iou = MetricsUtils.calculate_iou(det_bbox, gt['bbox'])
                        if iou >= iou_threshold:
                            if not gt.get('matched', False):
                                tp[det_idx] = 1
                                gt['matched'] = True
                                matched = True
                                break
                
                if not matched:
                    fp[det_idx] = 1
            
            # Calculate precision-recall curve
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            
            precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
            recalls = tp_cumsum / len(class_ground_truths)
            
            # Calculate AP using 11-point interpolation
            ap = 0
            for t in np.arange(0, 1.1, 0.1):
                mask = recalls >= t
                if np.any(mask):
                    ap += np.max(precisions[mask])
            
            aps.append(ap / 11.0)
        
        return np.mean(aps) if aps else 0.0


class FileUtils:
    """Utility class for file operations."""
    
    @staticmethod
    def create_directory(path: str) -> bool:
        """
        Create directory if it doesn't exist.
        
        Args:
            path: Directory path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
            return True
        except Exception as e:
            print(f"Error creating directory: {e}")
            return False
    
    @staticmethod
    def get_file_list(directory: str, extensions: List[str] = None) -> List[str]:
        """
        Get list of files in directory with specified extensions.
        
        Args:
            directory: Directory path
            extensions: List of file extensions to include
            
        Returns:
            List of file paths
        """
        path = Path(directory)
        if not path.exists():
            return []
        
        if extensions is None:
            return [str(f) for f in path.rglob('*') if f.is_file()]
        else:
            files = []
            for ext in extensions:
                files.extend([str(f) for f in path.rglob(f'*{ext}') if f.is_file()])
            return files
    
    @staticmethod
    def save_json(data: Dict[str, Any], file_path: str) -> bool:
        """
        Save data to JSON file.
        
        Args:
            data: Data to save
            file_path: Output file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving JSON: {e}")
            return False
    
    @staticmethod
    def load_json(file_path: str) -> Optional[Dict[str, Any]]:
        """
        Load data from JSON file.
        
        Args:
            file_path: Input file path
            
        Returns:
            Loaded data or None if failed
        """
        try:
            with open(file_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading JSON: {e}")
            return None
    
    @staticmethod
    def save_pickle(data: Any, file_path: str) -> bool:
        """
        Save data to pickle file.
        
        Args:
            data: Data to save
            file_path: Output file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with open(file_path, 'wb') as f:
                pickle.dump(data, f)
            return True
        except Exception as e:
            print(f"Error saving pickle: {e}")
            return False
    
    @staticmethod
    def load_pickle(file_path: str) -> Optional[Any]:
        """
        Load data from pickle file.
        
        Args:
            file_path: Input file path
            
        Returns:
            Loaded data or None if failed
        """
        try:
            with open(file_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Error loading pickle: {e}")
            return None
    
    @staticmethod
    def get_file_hash(file_path: str) -> str:
        """
        Calculate MD5 hash of file.
        
        Args:
            file_path: File path
            
        Returns:
            MD5 hash string
        """
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()


class LoggerUtils:
    """Utility class for logging."""
    
    @staticmethod
    def setup_logger(name: str, log_file: str, level: str = 'INFO') -> logging.Logger:
        """
        Setup logger with file and console handlers.
        
        Args:
            name: Logger name
            log_file: Log file path
            level: Logging level
            
        Returns:
            Configured logger
        """
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, level.upper()))
        
        # Create formatters
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        return logger
    
    @staticmethod
    def log_experiment(config: Dict[str, Any], results: Dict[str, Any],
                      log_file: str) -> None:
        """
        Log experiment configuration and results.
        
        Args:
            config: Experiment configuration
            results: Experiment results
            log_file: Log file path
        """
        timestamp = datetime.now().isoformat()
        
        log_entry = {
            'timestamp': timestamp,
            'config': config,
            'results': results
        }
        
        # Load existing logs
        logs = []
        if os.path.exists(log_file):
            logs = FileUtils.load_json(log_file) or []
        
        # Add new entry
        logs.append(log_entry)
        
        # Save logs
        FileUtils.save_json(logs, log_file)


def main():
    """Example usage of utility functions."""
    print("Computer vision utilities module loaded successfully!")
    print("Available utility classes:")
    print("- ImageUtils: Image loading, saving, and manipulation")
    print("- VisualizationUtils: Plotting and visualization functions")
    print("- MetricsUtils: Performance metrics calculation")
    print("- FileUtils: File operations and data persistence")
    print("- LoggerUtils: Logging and experiment tracking")
    
    # Example usage
    print("\nExample usage:")
    print("image = ImageUtils.load_image('path/to/image.jpg')")
    print("info = ImageUtils.get_image_info(image)")
    print("VisualizationUtils.plot_image_comparison([img1, img2], ['Original', 'Processed'])")
    print("psnr = MetricsUtils.calculate_psnr(img1, img2)")
    print("FileUtils.save_json(data, 'output.json')")


if __name__ == "__main__":
    main()
