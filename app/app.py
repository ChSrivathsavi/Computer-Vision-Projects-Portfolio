"""
Flask Web Application for Computer Vision Projects Portfolio
This provides a simple web interface for demonstrating CV capabilities.
"""

from flask import Flask, render_template, request, jsonify, send_file
import os
import sys
from pathlib import Path

# Add src directory to Python path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from preprocessing import ImagePreprocessor
from augmentation import ImageAugmentor
from utils import ImageUtils, VisualizationUtils
import cv2
import numpy as np
import base64
from io import BytesIO

app = Flask(__name__)

# Initialize components
preprocessor = ImagePreprocessor()
augmentor = ImageAugmentor()

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

@app.route('/')
def index():
    """Main page with portfolio overview."""
    return render_template('index.html')

@app.route('/preprocessing')
def preprocessing():
    """Image preprocessing demo page."""
    return render_template('preprocessing.html')

@app.route('/augmentation')
def augmentation():
    """Data augmentation demo page."""
    return render_template('augmentation.html')

@app.route('/api/preprocess', methods=['POST'])
def api_preprocess():
    """API endpoint for image preprocessing."""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Get preprocessing parameters
        operation = request.form.get('operation', 'denoise')
        method = request.form.get('method', 'gaussian')
        
        # Save uploaded file
        filename = 'input_' + file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load and process image
        image = cv2.imread(filepath)
        if image is None:
            return jsonify({'error': 'Invalid image file'}), 400
        
        # Apply preprocessing
        if operation == 'denoise':
            processed = preprocessor.denoise_image(image, method=method)
        elif operation == 'enhance_contrast':
            processed = preprocessor.enhance_contrast(image, method=method)
        elif operation == 'sharpen':
            processed = preprocessor.sharpen_image(image, method=method)
        elif operation == 'edge_detection':
            processed = preprocessor.edge_detection(image, method=method)
        else:
            return jsonify({'error': 'Unknown operation'}), 400
        
        # Save processed image
        output_filename = 'processed_' + file.filename
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
        cv2.imwrite(output_path, processed)
        
        # Convert to base64 for display
        _, buffer = cv2.imencode('.jpg', processed)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Clean up
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'processed_image': f'data:image/jpeg;base64,{img_base64}',
            'output_filename': output_filename
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/augment', methods=['POST'])
def api_augment():
    """API endpoint for data augmentation."""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Get augmentation parameters
        augmentation_type = request.form.get('type', 'rotate')
        
        # Save uploaded file
        filename = 'input_' + file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load and process image
        image = cv2.imread(filepath)
        if image is None:
            return jsonify({'error': 'Invalid image file'}), 400
        
        # Apply augmentation
        if augmentation_type == 'rotate':
            angle = float(request.form.get('angle', 45))
            augmented = augmentor.rotate_image(image, angle)
        elif augmentation_type == 'flip':
            direction = request.form.get('direction', 'horizontal')
            augmented = augmentor.flip_image(image, direction)
        elif augmentation_type == 'brightness':
            factor = float(request.form.get('factor', 1.2))
            augmented = augmentor.adjust_brightness(image, factor)
        elif augmentation_type == 'noise':
            noise_type = request.form.get('noise_type', 'gaussian')
            augmented = augmentor.add_noise(image, noise_type)
        else:
            return jsonify({'error': 'Unknown augmentation type'}), 400
        
        # Save augmented image
        output_filename = 'augmented_' + file.filename
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
        cv2.imwrite(output_path, augmented)
        
        # Convert to base64 for display
        _, buffer = cv2.imencode('.jpg', augmented)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Clean up
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'augmented_image': f'data:image/jpeg;base64,{img_base64}',
            'output_filename': output_filename
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<filename>')
def download_file(filename):
    """Download processed files."""
    try:
        file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        if os.path.exists(file_path):
            return send_file(file_path, as_attachment=True)
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'version': '1.0.0',
        'endpoints': [
            '/api/preprocess',
            '/api/augment',
            '/api/health',
            '/download/<filename>'
        ]
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
