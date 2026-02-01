"""
Deepfake Detection - Prediction Script
Predict on new videos or images using trained model
"""

import torch
import cv2
import numpy as np
from torchvision import transforms
import face_recognition
import os
import sys

from model import create_model


def frame_extract(path):
    """Extract frames from video"""
    vidObj = cv2.VideoCapture(path)
    success = 1
    while success:
        success, image = vidObj.read()
        if success:
            yield image


def preprocess_video(video_path, sequence_length=20, transform=None):
    """
    Preprocess a video for prediction
    
    Args:
        video_path: Path to video file
        sequence_length: Number of frames to extract
        transform: Transformations to apply
    
    Returns:
        Tensor of preprocessed frames
    """
    frames = []
    
    for i, frame in enumerate(frame_extract(video_path)):
        if transform:
            frames.append(transform(frame))
        else:
            frames.append(torch.tensor(frame))
        
        if len(frames) >= sequence_length:
            break
    
    # Ensure we have enough frames
    while len(frames) < sequence_length:
        if len(frames) > 0:
            frames.append(frames[-1])  # Duplicate last frame
        else:
            # If no frames extracted, return None
            return None
    
    frames = torch.stack(frames[:sequence_length])
    
    return frames


def preprocess_image(image_path, sequence_length=20, transform=None):
    """
    Preprocess an image for prediction by creating a video sequence
    
    Args:
        image_path: Path to image file
        sequence_length: Number of frames to create
        transform: Transformations to apply
    
    Returns:
        Tensor of preprocessed frames
    """
    # Load image
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return None
    
    # Detect and crop face
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_image)
    
    if len(face_locations) == 0:
        print("Warning: No face detected in image. Using full image.")
        face_crop = image
    else:
        # Crop to face
        top, right, bottom, left = face_locations[0]
        face_crop = image[top:bottom, left:right]
    
    # Resize to model input size
    face_resized = cv2.resize(face_crop, (112, 112))
    
    # Create sequence by replicating the frame
    frames = []
    for _ in range(sequence_length):
        if transform:
            frames.append(transform(face_resized))
        else:
            frames.append(torch.tensor(face_resized))
    
    frames = torch.stack(frames)
    
    return frames


def predict_video(model, video_path, device, sequence_length=20):
    """
    Predict if a video is real or fake
    
    Args:
        model: Trained model
        video_path: Path to video file
        device: Device to run prediction on
        sequence_length: Number of frames to use
    
    Returns:
        prediction (0=fake, 1=real), confidence, probabilities
    """
    # Define transforms
    im_size = 112
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    test_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((im_size, im_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # Preprocess video
    frames = preprocess_video(video_path, sequence_length, test_transforms)
    
    if frames is None:
        return None, None, None
    
    # Add batch dimension
    frames = frames.unsqueeze(0)  # (1, seq_len, C, H, W)
    frames = frames.to(device)
    
    # Predict
    model.eval()
    with torch.no_grad():
        _, outputs = model(frames)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, 1)
    
    prediction = prediction.cpu().item()
    confidence = confidence.cpu().item()
    probabilities = probabilities.cpu().numpy()[0]
    
    return prediction, confidence, probabilities


def predict_image(model, image_path, device, sequence_length=20):
    """
    Predict if an image is real or fake
    
    Args:
        model: Trained model
        image_path: Path to image file
        device: Device to run prediction on
        sequence_length: Number of frames to create
    
    Returns:
        prediction (0=fake, 1=real), confidence, probabilities
    """
    # Define transforms
    im_size = 112
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    test_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((im_size, im_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # Preprocess image
    frames = preprocess_image(image_path, sequence_length, test_transforms)
    
    if frames is None:
        return None, None, None
    
    # Add batch dimension
    frames = frames.unsqueeze(0)  # (1, seq_len, C, H, W)
    frames = frames.to(device)
    
    # Predict
    model.eval()
    with torch.no_grad():
        _, outputs = model(frames)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, 1)
    
    prediction = prediction.cpu().item()
    confidence = confidence.cpu().item()
    probabilities = probabilities.cpu().numpy()[0]
    
    return prediction, confidence, probabilities


def load_trained_model(model_path, device):
    """
    Load a trained model
    
    Args:
        model_path: Path to saved model weights
        device: Device to load model on
    
    Returns:
        Loaded model
    """
    model = create_model(num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from {model_path}")
    
    return model


def predict_file(model_path, file_path, sequence_length=20):
    """
    High-level function to predict on a video or image file
    
    Args:
        model_path: Path to trained model
        file_path: Path to video or image file
        sequence_length: Number of frames to use
    
    Returns:
        Dictionary with prediction results
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {model_path}...")
    model = load_trained_model(model_path, device)
    
    # Determine file type
    file_ext = os.path.splitext(file_path)[1].lower()
    
    if file_ext in ['.mp4', '.avi', '.mov', '.mkv']:
        print(f"Processing video: {file_path}")
        prediction, confidence, probabilities = predict_video(
            model, file_path, device, sequence_length
        )
    elif file_ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        print(f"Processing image: {file_path}")
        prediction, confidence, probabilities = predict_image(
            model, file_path, device, sequence_length
        )
    else:
        print(f"Unsupported file type: {file_ext}")
        return None
    
    if prediction is None:
        print("Error: Could not process file")
        return None
    
    # Format results
    label = "REAL" if prediction == 1 else "FAKE"
    
    result = {
        'file': file_path,
        'prediction': prediction,
        'label': label,
        'confidence': confidence,
        'probability_fake': probabilities[0],
        'probability_real': probabilities[1]
    }
    
    # Print results
    print("\n" + "=" * 50)
    print("PREDICTION RESULTS")
    print("=" * 50)
    print(f"File: {os.path.basename(file_path)}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print(f"Probability (FAKE): {probabilities[0] * 100:.2f}%")
    print(f"Probability (REAL): {probabilities[1] * 100:.2f}%")
    print("=" * 50)
    
    return result


def batch_predict(model_path, file_paths, sequence_length=20, output_csv=None):
    """
    Predict on multiple files
    
    Args:
        model_path: Path to trained model
        file_paths: List of file paths to predict on
        sequence_length: Number of frames to use
        output_csv: Path to save results CSV (optional)
    
    Returns:
        List of prediction results
    """
    import pandas as pd
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model once
    print(f"Loading model from {model_path}...")
    model = load_trained_model(model_path, device)
    
    results = []
    
    print(f"\nProcessing {len(file_paths)} files...")
    print("=" * 50)
    
    for i, file_path in enumerate(file_paths, 1):
        print(f"\n[{i}/{len(file_paths)}] Processing: {os.path.basename(file_path)}")
        
        # Determine file type
        file_ext = os.path.splitext(file_path)[1].lower()
        
        try:
            if file_ext in ['.mp4', '.avi', '.mov', '.mkv']:
                prediction, confidence, probabilities = predict_video(
                    model, file_path, device, sequence_length
                )
            elif file_ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                prediction, confidence, probabilities = predict_image(
                    model, file_path, device, sequence_length
                )
            else:
                print(f"Skipping unsupported file type: {file_ext}")
                continue
            
            if prediction is None:
                print("Error: Could not process file")
                continue
            
            label = "REAL" if prediction == 1 else "FAKE"
            
            result = {
                'file': os.path.basename(file_path),
                'prediction': prediction,
                'label': label,
                'confidence': confidence,
                'probability_fake': probabilities[0],
                'probability_real': probabilities[1]
            }
            
            results.append(result)
            
            print(f"Prediction: {label} (Confidence: {confidence * 100:.2f}%)")
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue
    
    # Save to CSV if requested
    if output_csv and len(results) > 0:
        df = pd.DataFrame(results)
        df.to_csv(output_csv, index=False)
        print(f"\nResults saved to {output_csv}")
    
    print("\n" + "=" * 50)
    print(f"Processed {len(results)} files successfully")
    print("=" * 50)
    
    return results


if __name__ == "__main__":
    # Example usage for single file
    if len(sys.argv) > 2:
        model_path = sys.argv[1]
        file_path = sys.argv[2]
        predict_file(model_path, file_path)
    else:
        print("Usage: python 05_predict.py <model_path> <file_path>")
        print("\nExample:")
        print("  python 05_predict.py outputs/best_model.pt test_video.mp4")
        print("  python 05_predict.py outputs/best_model.pt test_image.jpg")
