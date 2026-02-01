"""
Deepfake Detection - Dataset and DataLoader
Handles loading and preprocessing of video data for training
"""

import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import pandas as pd
from torchvision import transforms
import os


def frame_extract(path):
    """Extract frames from video"""
    vidObj = cv2.VideoCapture(path)
    success = 1
    while success:
        success, image = vidObj.read()
        if success:
            yield image


class ValidationDataset(Dataset):
    """Dataset class for loading preprocessed videos"""
    
    def __init__(self, video_names, labels, sequence_length=20, 
                 transform=None, video_dir=''):
        """
        Args:
            video_names: List of video file names
            labels: List of corresponding labels (0=fake, 1=real)
            sequence_length: Number of frames to extract from each video
            transform: Transformations to apply to frames
            video_dir: Directory containing video files
        """
        self.video_names = video_names
        self.labels = labels
        self.transform = transform
        self.count = sequence_length
        self.video_dir = video_dir
        
    def __len__(self):
        return len(self.video_names)
    
    def __getitem__(self, idx):
        """Get a video and its label"""
        video_path = os.path.join(self.video_dir, self.video_names[idx])
        
        frames = []
        
        # Extract frames
        for i, frame in enumerate(frame_extract(video_path)):
            if self.transform:
                frames.append(self.transform(frame))
            else:
                frames.append(torch.tensor(frame))
            
            if len(frames) == self.count:
                break
        
        # Stack frames into tensor
        frames = torch.stack(frames)
        frames = frames[:self.count]  # Ensure exact count
        
        label = self.labels[idx]
        
        return frames, label


def prepare_data_from_csv(csv_path, video_dir, train_split=0.8, 
                          sequence_length=20, batch_size=4):
    """
    Prepare train and validation data loaders from CSV file
    
    Args:
        csv_path: Path to CSV file with columns ['video_name', 'label']
        video_dir: Directory containing video files
        train_split: Fraction of data to use for training
        sequence_length: Number of frames per video
        batch_size: Batch size for data loaders
    
    Returns:
        train_loader, valid_loader, dataset_info
    """
    # Load CSV
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} videos from CSV")
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Split
    train_size = int(len(df) * train_split)
    train_df = df[:train_size]
    valid_df = df[train_size:]
    
    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(valid_df)}")
    
    # Count labels
    print(f"\nTraining set distribution:")
    print(train_df['label'].value_counts())
    print(f"\nValidation set distribution:")
    print(valid_df['label'].value_counts())
    
    # Define transforms
    im_size = 112
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    train_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((im_size, im_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    valid_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((im_size, im_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # Create datasets
    train_dataset = ValidationDataset(
        video_names=train_df['video_name'].tolist(),
        labels=train_df['label'].tolist(),
        sequence_length=sequence_length,
        transform=train_transforms,
        video_dir=video_dir
    )
    
    valid_dataset = ValidationDataset(
        video_names=valid_df['video_name'].tolist(),
        labels=valid_df['label'].tolist(),
        sequence_length=sequence_length,
        transform=valid_transforms,
        video_dir=video_dir
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    dataset_info = {
        'train_size': len(train_df),
        'valid_size': len(valid_df),
        'num_classes': 2,
        'sequence_length': sequence_length
    }
    
    return train_loader, valid_loader, dataset_info


def create_csv_from_directories(real_video_dir, fake_video_dir, output_csv):
    """
    Create a CSV file from real and fake video directories
    
    Args:
        real_video_dir: Directory containing real videos
        fake_video_dir: Directory containing fake videos
        output_csv: Path to save output CSV
    """
    import glob
    
    data = []
    
    # Get real videos
    real_videos = glob.glob(os.path.join(real_video_dir, '*.mp4'))
    for video_path in real_videos:
        video_name = os.path.basename(video_path)
        data.append({'video_name': video_name, 'label': 1})  # 1 = Real
    
    # Get fake videos
    fake_videos = glob.glob(os.path.join(fake_video_dir, '*.mp4'))
    for video_path in fake_videos:
        video_name = os.path.basename(video_path)
        data.append({'video_name': video_name, 'label': 0})  # 0 = Fake
    
    # Create DataFrame
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
    
    # Save to CSV
    df.to_csv(output_csv, index=False)
    
    print(f"Created CSV with {len(df)} videos")
    print(f"Real videos: {len(real_videos)}")
    print(f"Fake videos: {len(fake_videos)}")
    print(f"Saved to: {output_csv}")
    
    return df


class SingleImageDataset(Dataset):
    """Dataset for single image prediction"""
    
    def __init__(self, image_path, sequence_length=20, transform=None):
        """
        Args:
            image_path: Path to image file
            sequence_length: Number of frames to replicate
            transform: Transformations to apply
        """
        self.image_path = image_path
        self.sequence_length = sequence_length
        self.transform = transform
        
    def __len__(self):
        return 1
    
    def __getitem__(self, idx):
        """Get processed image as video sequence"""
        # Load image
        image = cv2.imread(self.image_path)
        
        frames = []
        for _ in range(self.sequence_length):
            if self.transform:
                frames.append(self.transform(image))
            else:
                frames.append(torch.tensor(image))
        
        frames = torch.stack(frames)
        
        return frames, 0  # Dummy label


if __name__ == "__main__":
    print("=" * 50)
    print("DATASET UTILITIES TEST")
    print("=" * 50)
    
    # Example: Create CSV from directories
    # create_csv_from_directories(
    #     real_video_dir='/path/to/real_videos',
    #     fake_video_dir='/path/to/fake_videos',
    #     output_csv='/path/to/labels.csv'
    # )
    
    print("\nDataset utilities loaded successfully!")
