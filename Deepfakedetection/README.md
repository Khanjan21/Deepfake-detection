# Deepfake Detection System

A complete deepfake detection system using ResNeXt-50 + LSTM architecture for identifying fake and real videos/images.

## 🏗️ Architecture

### System Overview
```
Input Video/Image
    ↓
Preprocessing (Face Detection & Cropping)
    ↓
Feature Extraction (ResNeXt-50)
    ↓
Temporal Modeling (LSTM)
    ↓
Classification (Fake/Real)
```

### Model Architecture

1. **ResNeXt-50 Backbone**
   - Pretrained on ImageNet
   - Extracts spatial features from video frames
   - Output: 2048-dimensional feature vectors

2. **Sequential Layer**
   - Aggregates features from multiple frames
   - Creates temporal sequence

3. **LSTM Network**
   - 1 layer with 2048 latent dimensions
   - 2048 hidden dimensions
   - 0.4 dropout for regularization
   - Captures temporal patterns

4. **Classification Head**
   - Linear layer: 2048 → 2 classes
   - Adaptive average pooling
   - Softmax activation

## 📁 Project Structure

```
deepfake-detection/
├── 01_preprocessing.py          # Video preprocessing and face extraction
├── 02_model.py                  # Model architecture definition
├── 03_dataset.py               # Dataset and DataLoader utilities
├── 04_train.py                 # Training script
├── 05_predict.py               # Prediction on new data
├── Deepfake_Detection_Complete.ipynb  # Complete Google Colab notebook
├── README.md                   # This file
└── requirements.txt            # Python dependencies
```

## 🚀 Quick Start

### Option 1: Google Colab (Recommended)

1. Upload `Deepfake_Detection_Complete.ipynb` to Google Colab
2. Enable GPU: Runtime → Change runtime type → GPU
3. Run all cells sequentially
4. Update paths to your Google Drive folders

### Option 2: Local Setup

```bash
# Clone/download the repository
cd deepfake-detection

# Install dependencies
pip install -r requirements.txt

# Run preprocessing
python 01_preprocessing.py

# Train the model
python 04_train.py

# Make predictions
python 05_predict.py model.pt test_video.mp4
```

## 📋 Requirements

```
torch>=1.9.0
torchvision>=0.10.0
opencv-python>=4.5.0
face_recognition>=1.3.0
numpy>=1.19.0
pandas>=1.2.0
matplotlib>=3.3.0
seaborn>=0.11.0
scikit-learn>=0.24.0
tqdm>=4.60.0
```

## 📊 Datasets

### Supported Datasets

1. **FaceForensics++**
   - Contains real and manipulated videos
   - Multiple manipulation methods

2. **Celeb-DF**
   - Celebrity deepfake videos
   - High-quality deepfakes

3. **Deepfake Detection Challenge (DFDC)**
   - Large-scale dataset
   - Diverse manipulation techniques

### Dataset Structure

```
data/
├── real_videos/
│   ├── video1.mp4
│   ├── video2.mp4
│   └── ...
└── fake_videos/
    ├── video1.mp4
    ├── video2.mp4
    └── ...
```

## 🔧 Usage Guide

### 1. Preprocessing

```python
from preprocessing import create_face_videos, get_video_statistics

# Get video files
video_files = glob.glob('data/*.mp4')

# Get statistics
valid_videos, frame_counts = get_video_statistics(video_files)

# Process videos (extract faces)
create_face_videos(valid_videos, 'processed_videos/', max_frames=150)
```

### 2. Create Labels CSV

```python
from dataset import create_csv_from_directories

create_csv_from_directories(
    real_video_dir='processed_videos/real/',
    fake_video_dir='processed_videos/fake/',
    output_csv='labels.csv'
)
```

### 3. Training

```python
from train import train_model

train_model(
    csv_path='labels.csv',
    video_dir='processed_videos/',
    output_dir='outputs/',
    num_epochs=20,
    batch_size=4,
    learning_rate=1e-5,
    sequence_length=20,
    train_split=0.8
)
```

### 4. Prediction

#### For Videos:
```python
from predict import predict_file

result = predict_file(
    model_path='outputs/best_model.pt',
    file_path='test_video.mp4',
    sequence_length=20
)
```

#### For Images:
```python
result = predict_file(
    model_path='outputs/best_model.pt',
    file_path='test_image.jpg',
    sequence_length=20
)
```

#### Batch Prediction:
```python
from predict import batch_predict

results = batch_predict(
    model_path='outputs/best_model.pt',
    file_paths=['video1.mp4', 'video2.mp4', 'image1.jpg'],
    output_csv='predictions.csv'
)
```

## 📈 Training Configuration

### Default Hyperparameters

```python
NUM_EPOCHS = 20
BATCH_SIZE = 4
LEARNING_RATE = 1e-5
SEQUENCE_LENGTH = 20  # Number of frames per video
TRAIN_SPLIT = 0.8
IMAGE_SIZE = 112x112
```

### Data Augmentation (Training Only)

- Random horizontal flip (p=0.5)
- Random rotation (±10 degrees)
- Color jitter (brightness, contrast, saturation: ±0.2)
- Normalization (ImageNet mean/std)

## 📊 Model Performance

### Expected Results

- **Accuracy**: 85-95% (depending on dataset)
- **Precision**: 85-95%
- **Recall**: 85-95%
- **F1-Score**: 85-95%

### Training Time

- **GPU (Tesla T4)**: ~2-3 hours for 20 epochs (10K videos)
- **GPU (V100)**: ~1-2 hours for 20 epochs (10K videos)
- **CPU**: Not recommended (very slow)

## 🎯 Features

### ✅ Preprocessing
- Automatic face detection and cropping
- Video statistics analysis
- Batch processing with progress tracking
- Face-only video generation

### ✅ Training
- Transfer learning with pretrained ResNeXt-50
- LSTM for temporal modeling
- Automatic checkpointing
- Best model saving
- Training history visualization
- Confusion matrix generation

### ✅ Prediction
- Support for videos and images
- Single file prediction
- Batch prediction
- Confidence scores
- Probability distributions
- CSV export

### ✅ Special Features
- **Image Support**: Can predict on single images
- **Face Detection**: Automatically detects and crops faces
- **GPU Acceleration**: Full CUDA support
- **Visualization**: Training curves and confusion matrices

## 🔍 How It Works

### For Videos:
1. Extract frames from video
2. Detect faces in frames using face_recognition
3. Crop to face region (112x112)
4. Feed sequence to ResNeXt-50 for feature extraction
5. Pass features through LSTM for temporal modeling
6. Classify as REAL or FAKE

### For Images:
1. Detect face in image
2. Crop to face region (112x112)
3. Replicate frame 20 times to create video sequence
4. Process same as video

## 📝 Notes

### Important Considerations

1. **GPU Required**: Training requires GPU for reasonable speed
2. **Memory**: Batch size of 4 recommended for GPUs with 8GB+ VRAM
3. **Video Quality**: Better results with high-quality videos
4. **Face Detection**: Videos must contain clearly visible faces
5. **Dataset Balance**: Use balanced real/fake ratio for best results

### Limitations

1. May struggle with:
   - Low-quality videos
   - Heavily compressed videos
   - Multiple faces in frame (uses first detected)
   - No face in frame

2. Performance depends on:
   - Training dataset quality
   - Training dataset diversity
   - Video quality
   - Face visibility

## 🐛 Troubleshooting

### Common Issues

1. **Out of Memory Error**
   - Reduce batch size
   - Reduce sequence length
   - Use smaller image size

2. **Face Not Detected**
   - Ensure face is visible
   - Try different image/video
   - Check image quality

3. **Poor Accuracy**
   - Train for more epochs
   - Use more training data
   - Check data quality
   - Verify labels are correct

4. **Slow Training**
   - Ensure GPU is enabled
   - Reduce number of workers
   - Use smaller dataset for testing

## 📚 References

### Architecture
- ResNeXt: "Aggregated Residual Transformations for Deep Neural Networks"
- LSTM: "Long Short-Term Memory"

### Datasets
- FaceForensics++: https://github.com/ondyari/FaceForensics
- Celeb-DF: http://www.cs.albany.edu/~lsw/celeb-deepfakeforensics.html
- DFDC: https://www.kaggle.com/c/deepfake-detection-challenge

## 📄 License

This project is for educational and research purposes.

## 🤝 Contributing

Feel free to open issues or submit pull requests for improvements!

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Happy Deepfake Detection! 🔍**
