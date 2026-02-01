"""
Deepfake Detection - Preprocessing Pipeline
This script handles video preprocessing including frame extraction, face detection, and cropping.
"""

import cv2
import face_recognition
import numpy as np
import glob
import os
from tqdm import tqdm
import json


def frame_extract(path):
    """Extract frames from video"""
    vidObj = cv2.VideoCapture(path)
    success = 1
    while success:
        success, image = vidObj.read()
        if success:
            yield image


def create_face_videos(video_paths, output_dir, max_frames=150):
    """
    Process videos to extract and crop faces
    
    Args:
        video_paths: List of video file paths
        output_dir: Directory to save processed videos
        max_frames: Maximum number of frames to process per video
    """
    os.makedirs(output_dir, exist_ok=True)
    
    already_present = glob.glob(os.path.join(output_dir, '*.mp4'))
    print(f"Already processed videos: {len(already_present)}")
    
    for video_path in tqdm(video_paths, desc="Processing videos"):
        output_path = os.path.join(output_dir, os.path.basename(video_path))
        
        # Skip if already processed
        if os.path.exists(output_path):
            print(f"Already exists: {output_path}")
            continue
        
        frames = []
        out = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'),
            30,
            (112, 112)
        )
        
        try:
            for idx, frame in enumerate(frame_extract(video_path)):
                if idx > max_frames:
                    break
                
                frames.append(frame)
                
                # Process in batches of 4 frames
                if len(frames) == 4:
                    # Detect faces in batch
                    face_locations = face_recognition.batch_face_locations(frames)
                    
                    for i, face_locs in enumerate(face_locations):
                        if len(face_locs) > 0:
                            top, right, bottom, left = face_locs[0]
                            try:
                                face_crop = frames[i][top:bottom, left:right, :]
                                face_resized = cv2.resize(face_crop, (112, 112))
                                out.write(face_resized)
                            except Exception as e:
                                print(f"Error processing frame: {e}")
                    
                    frames = []
            
        except Exception as e:
            print(f"Error processing video {video_path}: {e}")
        finally:
            out.release()


def get_video_statistics(video_paths):
    """Get statistics about video frame counts"""
    frame_counts = []
    valid_videos = []
    
    for video_path in tqdm(video_paths, desc="Analyzing videos"):
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        if frame_count >= 100:  # Minimum frame requirement
            frame_counts.append(frame_count)
            valid_videos.append(video_path)
    
    print(f"\nTotal valid videos: {len(valid_videos)}")
    print(f"Average frames per video: {np.mean(frame_counts):.2f}")
    print(f"Min frames: {np.min(frame_counts)}")
    print(f"Max frames: {np.max(frame_counts)}")
    
    return valid_videos, frame_counts


def preprocess_single_image(image_path, output_size=(112, 112)):
    """
    Preprocess a single image by detecting and cropping face
    
    Args:
        image_path: Path to input image
        output_size: Size to resize face crop
    
    Returns:
        Cropped and resized face image, or None if no face found
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not load image: {image_path}")
        return None
    
    # Convert BGR to RGB for face_recognition
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Detect faces
    face_locations = face_recognition.face_locations(rgb_image)
    
    if len(face_locations) == 0:
        print("No face detected in image")
        return None
    
    # Get the first face
    top, right, bottom, left = face_locations[0]
    
    # Crop and resize
    face_crop = image[top:bottom, left:right]
    face_resized = cv2.resize(face_crop, output_size)
    
    return face_resized


def create_video_from_image(image_path, output_video_path, num_frames=20):
    """
    Create a video from a single image by replicating frames
    This allows single images to be processed by the video-based model
    
    Args:
        image_path: Path to input image
        output_video_path: Path to save output video
        num_frames: Number of frames to create
    """
    face_image = preprocess_single_image(image_path)
    
    if face_image is None:
        return False
    
    # Create video writer
    out = cv2.VideoWriter(
        output_video_path,
        cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'),
        30,
        (112, 112)
    )
    
    # Write the same frame multiple times
    for _ in range(num_frames):
        out.write(face_image)
    
    out.release()
    return True


if __name__ == "__main__":
    # Example usage for video dataset
    print("=" * 50)
    print("DEEPFAKE DETECTION - PREPROCESSING")
    print("=" * 50)
    
    # Configure paths (modify these for your dataset)
    real_videos_path = "/path/to/real_videos/*.mp4"
    fake_videos_path = "/path/to/fake_videos/*.mp4"
    output_dir = "/path/to/processed_videos/"
    
    # Get video files
    video_files = glob.glob(real_videos_path) + glob.glob(fake_videos_path)
    print(f"\nFound {len(video_files)} videos")
    
    # Get statistics
    valid_videos, frame_counts = get_video_statistics(video_files)
    
    # Process videos
    print("\nStarting preprocessing...")
    create_face_videos(valid_videos, output_dir)
    
    print("\nPreprocessing complete!")
