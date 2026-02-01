# 📊 Deepfake Detection Datasets - Complete Guide

## Overview
This guide provides direct links and instructions for downloading various deepfake datasets for training your model.

---

## 🎯 Recommended Datasets (Choose One)

### 1. DFDC Preview Dataset (EASIEST - Recommended for Beginners)
**Size**: ~470 MB  
**Videos**: 5,000 videos (mix of real and fake)  
**Quality**: Good variety, manageable size  

#### Download Links:
- **Kaggle**: https://www.kaggle.com/c/deepfake-detection-challenge/data
- **Alternative**: https://www.kaggle.com/datasets/akash2sharma/deepfake-detection-challenge-dataset

#### How to Download:
```bash
# Using Kaggle API
kaggle competitions download -c deepfake-detection-challenge

# OR download manually from Kaggle website
```

#### Dataset Structure:
```
dfdc_train_part_0/
├── aagfhgtpmv.mp4
├── aapnvogymq.mp4
├── metadata.json
└── ...
```

---

### 2. Sample Dataset - Deepfake and Real Images
**Size**: ~100 MB  
**Content**: Images (can be converted to videos)  
**Quality**: Perfect for quick testing  

#### Download Links:
- **Kaggle**: https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images
- **Alternative**: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

#### How to Download:
```bash
kaggle datasets download -d manjilkarki/deepfake-and-real-images
unzip deepfake-and-real-images.zip
```

---

### 3. FaceForensics++ (BEST QUALITY)
**Size**: ~38 GB (compressed), ~500 GB (full)  
**Videos**: 1,000 real + 4,000 manipulated  
**Quality**: High quality, multiple manipulation techniques  

#### Download Links:
- **Official GitHub**: https://github.com/ondyari/FaceForensics
- **Kaggle Mirror**: https://www.kaggle.com/datasets/sorokin/faceforensics
- **Google Form**: Fill form at https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md

#### Manipulation Methods Included:
- Deepfakes
- Face2Face
- FaceSwap
- NeuralTextures

#### How to Download:
1. Fill the Google Form at the official repository
2. Receive download script via email
3. Run the download script:
```bash
python download-FaceForensics.py -d all -c c23 -t videos
```

---

### 4. Celeb-DF v2 (CELEBRITY DEEPFAKES)
**Size**: ~16 GB  
**Videos**: 590 real + 5,639 fake  
**Quality**: High quality celebrity deepfakes  

#### Download Links:
- **Official Website**: https://github.com/yuezunli/celeb-deepfakeforensics
- **Google Drive**: Available after filling form
- **Paper**: https://arxiv.org/abs/1909.12962

#### How to Download:
1. Visit: http://www.cs.albany.edu/~lsw/celeb-deepfakeforensics.html
2. Fill the request form
3. Receive Google Drive link via email
4. Download using gdown:
```bash
pip install gdown
gdown <google-drive-link>
```

---

### 5. DeeperForensics-1.0 (LARGEST DATASET)
**Size**: ~1.8 TB  
**Videos**: 60,000 videos  
**Quality**: Very high quality, diverse manipulations  

#### Download Links:
- **Official**: https://github.com/EndlessSora/DeeperForensics-1.0
- **Baidu Cloud**: Available after registration
- **Google Drive**: Available for academic use

---

## 🚀 Quick Start with Datasets

### Option A: Using Kaggle API (Recommended)

#### 1. Setup Kaggle
```bash
# Install Kaggle
pip install kaggle

# Create Kaggle API token
# 1. Go to https://www.kaggle.com/settings
# 2. Click "Create New API Token"
# 3. Save kaggle.json to ~/.kaggle/

# Set permissions
chmod 600 ~/.kaggle/kaggle.json
```

#### 2. Download DFDC Dataset
```bash
# Download dataset
kaggle competitions download -c deepfake-detection-challenge

# Unzip
unzip deepfake-detection-challenge.zip -d ./data/

# OR download sample dataset
kaggle datasets download -d manjilkarki/deepfake-and-real-images
unzip deepfake-and-real-images.zip -d ./data/
```

---

### Option B: Using Google Drive

#### 1. Install gdown
```bash
pip install gdown
```

#### 2. Download from Google Drive
```bash
# Example: Download a shared file
gdown https://drive.google.com/uc?id=FILE_ID

# Example: Download a folder
gdown --folder https://drive.google.com/drive/folders/FOLDER_ID
```

---

### Option C: Direct Download Links (Quick Testing)

#### Small Sample Datasets (100-500MB):
1. **Deepfake Images**: https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images
2. **140K Faces**: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
3. **DFDC Sample**: https://www.kaggle.com/datasets/akash2sharma/deepfake-detection-challenge-dataset

---

## 📁 Dataset Organization

### After downloading, organize your data like this:

```
data/
├── real/
│   ├── video001.mp4
│   ├── video002.mp4
│   └── ...
├── fake/
│   ├── video001.mp4
│   ├── video002.mp4
│   └── ...
└── metadata.json (optional)
```

### Conversion Script (if you have metadata.json):
```python
import json
import shutil
import os

# Load metadata
with open('metadata.json', 'r') as f:
    metadata = json.load(f)

# Create directories
os.makedirs('data/real', exist_ok=True)
os.makedirs('data/fake', exist_ok=True)

# Organize files
for filename, info in metadata.items():
    src = f'original_data/{filename}'
    if info['label'] == 'REAL':
        dst = f'data/real/{filename}'
    else:
        dst = f'data/fake/{filename}'
    shutil.copy(src, dst)
```

---

## 💡 Dataset Recommendations by Use Case

### For Quick Testing (1-2 hours):
✅ **Deepfake and Real Images** (100MB)  
- Link: https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images
- Perfect for: Learning, testing code, quick experiments

### For Serious Training (4-8 hours):
✅ **DFDC Preview** (470MB)  
- Link: https://www.kaggle.com/c/deepfake-detection-challenge
- Perfect for: Good balance of size and quality

### For Research/Production (1-2 days):
✅ **FaceForensics++** (38GB)  
- Link: https://github.com/ondyari/FaceForensics
- Perfect for: High-quality results, research papers

### For Maximum Performance (3-5 days):
✅ **Celeb-DF v2 + FaceForensics++** (54GB)  
- Perfect for: State-of-the-art results

---

## 📝 Dataset Statistics

| Dataset | Size | Real Videos | Fake Videos | Quality | Download Time |
|---------|------|-------------|-------------|---------|---------------|
| Sample Images | 100MB | 500 | 500 | Medium | 5 min |
| DFDC Preview | 470MB | 2,500 | 2,500 | Good | 15 min |
| FaceForensics++ | 38GB | 1,000 | 4,000 | High | 2-4 hours |
| Celeb-DF v2 | 16GB | 590 | 5,639 | High | 1-2 hours |
| DeeperForensics | 1.8TB | 10,000 | 50,000 | Very High | 1-2 days |

---

## 🔧 Jupyter Notebook Dataset Setup

### Complete Setup Code for Jupyter:

```python
# Cell 1: Install dependencies
!pip install kaggle gdown --quiet

# Cell 2: Setup Kaggle (upload kaggle.json first)
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# Cell 3: Download dataset (choose one)

# Option A: DFDC Preview (Recommended)
!kaggle competitions download -c deepfake-detection-challenge
!unzip -q deepfake-detection-challenge.zip -d ./data/

# Option B: Sample Images Dataset
!kaggle datasets download -d manjilkarki/deepfake-and-real-images
!unzip -q deepfake-and-real-images.zip -d ./data/

# Cell 4: Organize dataset
import os
import shutil
import glob

os.makedirs('data/real', exist_ok=True)
os.makedirs('data/fake', exist_ok=True)

# Move files based on your dataset structure
# Adjust this based on your downloaded dataset

print("Dataset ready!")
```

---

## ⚠️ Important Notes

### 1. Storage Requirements
- Ensure you have enough disk space
- DFDC Preview: 2GB free space
- FaceForensics++: 100GB free space
- Celeb-DF: 50GB free space

### 2. Download Time
- Depends on internet speed
- Sample datasets: 5-15 minutes
- Full datasets: 2-4 hours

### 3. Legal Considerations
- Most datasets require academic/research use only
- Check license before commercial use
- Some require filling request forms

### 4. Data Processing
- Videos need preprocessing (face extraction)
- This notebook handles preprocessing automatically
- Preprocessing takes 30min - 2 hours depending on dataset size

---

## 🆘 Troubleshooting

### Kaggle API not working?
```bash
# Check if kaggle.json exists
ls ~/.kaggle/kaggle.json

# Check permissions
chmod 600 ~/.kaggle/kaggle.json

# Test API
kaggle datasets list
```

### Download stuck?
- Try using a VPN
- Download in smaller batches
- Use alternative mirrors

### Not enough space?
- Use smaller sample datasets first
- Clean up unnecessary files
- Use cloud storage (Google Colab, AWS)

---

## 📞 Support

### Official Dataset Support:
- **FaceForensics++**: https://github.com/ondyari/FaceForensics/issues
- **Celeb-DF**: Contact via official website
- **DFDC**: https://www.kaggle.com/c/deepfake-detection-challenge/discussion

### Quick Links:
- **Kaggle Datasets**: https://www.kaggle.com/datasets?search=deepfake
- **Papers with Code**: https://paperswithcode.com/task/deepfake-detection
- **GitHub Collections**: Search "deepfake dataset" on GitHub

---

## ✅ Ready to Start!

Once you have your dataset:
1. Open `Deepfake_Detection_Jupyter.ipynb`
2. Update dataset paths
3. Run all cells
4. Wait for training to complete
5. Test on new videos/images!

**Happy Training! 🚀**
