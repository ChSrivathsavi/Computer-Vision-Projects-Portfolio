"""
Inference Module for Computer Vision Projects
This module contains comprehensive inference functions for various CV models.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional, Union, Dict, Any
import onnxruntime as ort
import tensorflow as tf
from pathlib import Path
import json
import time


class ModelInference:
    """Comprehensive model inference class for computer vision tasks."""
    
    def __init__(self, model_path: str, model_type: str = 'pytorch'):
        """
        Initialize the inference engine.
        
        Args:
            model_path: Path to the model file
            model_type: Type of model ('pytorch', 'onnx', 'tensorflow', 'opencv')
        """
        self.model_path = model_path
        self.model_type = model_type
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.load_model()
    
    def load_model(self):
        """Load the model based on the specified type."""
        if self.model_type == 'pytorch':
            self.model = torch.load(self.model_path, map_location=self.device)
            self.model.eval()
        elif self.model_type == 'onnx':
            self.model = ort.InferenceSession(self.model_path)
        elif self.model_type == 'tensorflow':
            self.model = tf.saved_model.load(self.model_path)
        elif self.model_type == 'opencv':
            self.model = cv2.dnn.readNet(self.model_path)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def preprocess_image(self, image: np.ndarray, input_size: Tuple[int, int],
                       normalize: bool = True) -> np.ndarray:
        """
        Preprocess image for inference.
        
        Args:
            image: Input image
            input_size: Target size (width, height)
            normalize: Whether to normalize pixel values
            
        Returns:
            Preprocessed image
        """
        # Resize image
        resized = cv2.resize(image, input_size)
        
        # Convert to float and normalize
        if normalize:
            resized = resized.astype(np.float32) / 255.0
        
        # Add batch dimension
        if len(resized.shape) == 3:
            resized = np.expand_dims(resized, axis=0)
        
        # Convert to CHW format if needed
        if len(resized.shape) == 4 and resized.shape[3] == 3:
            resized = np.transpose(resized, (0, 3, 1, 2))
        
        return resized
    
    def pytorch_inference(self, image: np.ndarray) -> np.ndarray:
        """
        Perform PyTorch inference.
        
        Args:
            image: Preprocessed input image
            
        Returns:
            Model output
        """
        with torch.no_grad():
            input_tensor = torch.from_numpy(image).to(self.device)
            output = self.model(input_tensor)
            return output.cpu().numpy()
    
    def onnx_inference(self, image: np.ndarray) -> np.ndarray:
        """
        Perform ONNX inference.
        
        Args:
            image: Preprocessed input image
            
        Returns:
            Model output
        """
        input_name = self.model.get_inputs()[0].name
        output = self.model.run(None, {input_name: image})
        return output[0]
    
    def tensorflow_inference(self, image: np.ndarray) -> np.ndarray:
        """
        Perform TensorFlow inference.
        
        Args:
            image: Preprocessed input image
            
        Returns:
            Model output
        """
        if hasattr(self.model, 'signatures'):
            infer = self.model.signatures['serving_default']
            output = infer(tf.constant(image))
            return list(output.values())[0].numpy()
        else:
            return self.model(image)
    
    def opencv_inference(self, image: np.ndarray) -> np.ndarray:
        """
        Perform OpenCV DNN inference.
        
        Args:
            image: Preprocessed input image
            
        Returns:
            Model output
        """
        self.model.setInput(image)
        return self.model.forward()
    
    def predict(self, image: np.ndarray, input_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """
        Perform inference on input image.
        
        Args:
            image: Input image
            input_size: Model input size
            
        Returns:
            Model predictions
        """
        # Preprocess image
        processed_image = self.preprocess_image(image, input_size)
        
        # Perform inference based on model type
        if self.model_type == 'pytorch':
            return self.pytorch_inference(processed_image)
        elif self.model_type == 'onnx':
            return self.onnx_inference(processed_image)
        elif self.model_type == 'tensorflow':
            return self.tensorflow_inference(processed_image)
        elif self.model_type == 'opencv':
            return self.opencv_inference(processed_image)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def batch_predict(self, images: List[np.ndarray], 
                     input_size: Tuple[int, int] = (224, 224),
                     batch_size: int = 32) -> List[np.ndarray]:
        """
        Perform batch inference on multiple images.
        
        Args:
            images: List of input images
            input_size: Model input size
            batch_size: Batch size for processing
            
        Returns:
            List of model predictions
        """
        predictions = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batch_processed = []
            
            for image in batch:
                processed = self.preprocess_image(image, input_size)
                batch_processed.append(processed.squeeze(0))
            
            batch_array = np.stack(batch_processed)
            
            if self.model_type == 'pytorch':
                batch_predictions = self.pytorch_inference(batch_array)
            elif self.model_type == 'onnx':
                batch_predictions = self.onnx_inference(batch_array)
            elif self.model_type == 'tensorflow':
                batch_predictions = self.tensorflow_inference(batch_array)
            elif self.model_type == 'opencv':
                batch_predictions = self.opencv_inference(batch_array)
            
            # Split batch predictions
            for j in range(len(batch)):
                if len(batch_predictions.shape) > 1:
                    predictions.append(batch_predictions[j])
                else:
                    predictions.append(batch_predictions)
        
        return predictions


class ObjectDetectionInference(ModelInference):
    """Specialized class for object detection inference."""
    
    def __init__(self, model_path: str, model_type: str = 'pytorch',
                 confidence_threshold: float = 0.5,
                 nms_threshold: float = 0.4):
        """
        Initialize object detection inference.
        
        Args:
            model_path: Path to the detection model
            model_type: Type of model
            confidence_threshold: Minimum confidence for detections
            nms_threshold: NMS threshold for filtering
        """
        super().__init__(model_path, model_type)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.class_names = self.load_class_names()
    
    def load_class_names(self) -> List[str]:
        """Load class names from COCO dataset."""
        # COCO class names
        return [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
            'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
            'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
            'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
            'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat',
            'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
            'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
            'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
            'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
            'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock',
            'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
    
    def postprocess_detections(self, detections: np.ndarray, 
                              image_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """
        Postprocess detection outputs.
        
        Args:
            detections: Raw detection outputs
            image_shape: Original image shape (height, width)
            
        Returns:
            List of detection dictionaries
        """
        h, w = image_shape
        results = []
        
        if len(detections.shape) == 3:
            detections = detections[0]  # Remove batch dimension
        
        for detection in detections:
            if len(detection) >= 6:  # bbox + confidence + class
                x1, y1, x2, y2, conf, cls = detection[:6]
                
                if conf > self.confidence_threshold:
                    # Scale coordinates to original image size
                    x1, y1, x2, y2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
                    
                    results.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': float(conf),
                        'class_id': int(cls),
                        'class_name': self.class_names[int(cls)] if int(cls) < len(self.class_names) else 'unknown'
                    })
        
        return results
    
    def detect_objects(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect objects in an image.
        
        Args:
            image: Input image
            
        Returns:
            List of detection results
        """
        # Perform inference
        detections = self.predict(image)
        
        # Postprocess results
        results = self.postprocess_detections(detections, image.shape[:2])
        
        # Apply NMS
        if results:
            results = self.apply_nms(results)
        
        return results
    
    def apply_nms(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Apply Non-Maximum Suppression to detections.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            Filtered detections
        """
        if not detections:
            return detections
        
        boxes = np.array([det['bbox'] for det in detections])
        scores = np.array([det['confidence'] for det in detections])
        
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(), scores.tolist(),
            self.confidence_threshold, self.nms_threshold
        )
        
        if len(indices) > 0:
            return [detections[i[0]] for i in indices]
        else:
            return []


class SegmentationInference(ModelInference):
    """Specialized class for semantic segmentation inference."""
    
    def __init__(self, model_path: str, model_type: str = 'pytorch',
                 num_classes: int = 21):
        """
        Initialize segmentation inference.
        
        Args:
            model_path: Path to the segmentation model
            model_type: Type of model
            num_classes: Number of segmentation classes
        """
        super().__init__(model_path, model_type)
        self.num_classes = num_classes
        self.class_colors = self.generate_class_colors()
    
    def generate_class_colors(self) -> np.ndarray:
        """Generate random colors for each class."""
        np.random.seed(42)
        colors = np.random.randint(0, 255, (self.num_classes, 3))
        return colors
    
    def postprocess_segmentation(self, segmentation_map: np.ndarray,
                                image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Postprocess segmentation output.
        
        Args:
            segmentation_map: Raw segmentation output
            image_shape: Original image shape
            
        Returns:
            Processed segmentation mask
        """
        if len(segmentation_map.shape) == 4:
            segmentation_map = segmentation_map[0]  # Remove batch dimension
        
        if len(segmentation_map.shape) == 3:
            # Convert from one-hot to class indices
            segmentation_map = np.argmax(segmentation_map, axis=0)
        
        # Resize to original image size
        segmentation_map = cv2.resize(segmentation_map.astype(np.uint8),
                                    (image_shape[1], image_shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
        
        return segmentation_map
    
    def create_colored_mask(self, segmentation_map: np.ndarray) -> np.ndarray:
        """
        Create colored segmentation mask.
        
        Args:
            segmentation_map: Segmentation map with class indices
            
        Returns:
            Colored mask
        """
        colored_mask = np.zeros((segmentation_map.shape[0], 
                                segmentation_map.shape[1], 3), dtype=np.uint8)
        
        for class_id in range(self.num_classes):
            mask = segmentation_map == class_id
            colored_mask[mask] = self.class_colors[class_id]
        
        return colored_mask
    
    def segment_image(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform semantic segmentation on an image.
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (segmentation_map, colored_mask)
        """
        # Perform inference
        segmentation_output = self.predict(image)
        
        # Postprocess results
        segmentation_map = self.postprocess_segmentation(segmentation_output, image.shape[:2])
        
        # Create colored mask
        colored_mask = self.create_colored_mask(segmentation_map)
        
        return segmentation_map, colored_mask


class FaceDetectionInference(ModelInference):
    """Specialized class for face detection inference."""
    
    def __init__(self, model_path: str, model_type: str = 'opencv'):
        """
        Initialize face detection inference.
        
        Args:
            model_path: Path to the face detection model
            model_type: Type of model (usually 'opencv' for face detection)
        """
        super().__init__(model_path, model_type)
    
    def detect_faces(self, image: np.ndarray, 
                    confidence_threshold: float = 0.7) -> List[Dict[str, Any]]:
        """
        Detect faces in an image.
        
        Args:
            image: Input image
            confidence_threshold: Minimum confidence for face detection
            
        Returns:
            List of face detection results
        """
        h, w = image.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), [104, 117, 123])
        
        # Perform inference
        self.model.setInput(blob)
        detections = self.model.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > confidence_threshold:
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                
                faces.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float(confidence)
                })
        
        return faces


class PerformanceBenchmark:
    """Class for benchmarking model performance."""
    
    def __init__(self, model_inference: ModelInference):
        """
        Initialize benchmark.
        
        Args:
            model_inference: Model inference instance
        """
        self.model_inference = model_inference
    
    def benchmark_inference_time(self, test_images: List[np.ndarray],
                                 num_runs: int = 100) -> Dict[str, float]:
        """
        Benchmark inference time.
        
        Args:
            test_images: List of test images
            num_runs: Number of inference runs
            
        Returns:
            Dictionary with timing statistics
        """
        times = []
        
        for _ in range(num_runs):
            image = np.random.choice(test_images)
            
            start_time = time.time()
            self.model_inference.predict(image)
            end_time = time.time()
            
            times.append(end_time - start_time)
        
        return {
            'mean_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'fps': 1.0 / np.mean(times)
        }
    
    def benchmark_memory_usage(self, test_images: List[np.ndarray]) -> Dict[str, float]:
        """
        Benchmark memory usage during inference.
        
        Args:
            test_images: List of test images
            
        Returns:
            Dictionary with memory statistics
        """
        import psutil
        import gc
        
        process = psutil.Process()
        
        # Baseline memory
        gc.collect()
        baseline_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Peak memory during inference
        peak_memory = baseline_memory
        
        for image in test_images:
            self.model_inference.predict(image)
            current_memory = process.memory_info().rss / 1024 / 1024
            peak_memory = max(peak_memory, current_memory)
        
        return {
            'baseline_memory_mb': baseline_memory,
            'peak_memory_mb': peak_memory,
            'memory_increase_mb': peak_memory - baseline_memory
        }


def main():
    """Example usage of the inference classes."""
    print("Model inference module loaded successfully!")
    print("Available classes:")
    print("- ModelInference: Base class for model inference")
    print("- ObjectDetectionInference: Specialized for object detection")
    print("- SegmentationInference: Specialized for semantic segmentation")
    print("- FaceDetectionInference: Specialized for face detection")
    print("- PerformanceBenchmark: For benchmarking model performance")
    print("\nSupported model types:")
    print("- PyTorch models (.pth, .pt)")
    print("- ONNX models (.onnx)")
    print("- TensorFlow models (.pb, SavedModel)")
    print("- OpenCV DNN models (.weights, .pb)")


if __name__ == "__main__":
    main()
