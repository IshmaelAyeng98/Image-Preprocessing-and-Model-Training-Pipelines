# Complete Deep Learning Preprocessing and Training Pipeline

A comprehensive, production-ready framework for medical imaging and general image deep learning tasks. This pipeline supports classification, regression, and multimodal learning with extensive preprocessing capabilities.

## 📦 What's Included

This package contains four main modules:

1. **`image_preprocessing_pipeline.py`** - Complete preprocessing pipeline with:
   - Multiple image format support (NIfTI, DICOM, PNG, JPG, TIFF)
   - Medical image preprocessing (N4 correction, skull stripping, registration)
   - Intensity normalization (Z-score, min-max, percentile, CLAHE)
   - Data augmentation using Albumentations
   - PyTorch Dataset classes for single and multimodal data

2. **`multimodal_models.py`** - Neural network architectures:
   - ResNet classifiers and regressors (18/34/50/101/152)
   - EfficientNet (B0-B7)
   - Custom CNN for medical imaging
   - Multimodal fusion networks (image + tabular data)
   - Multimodal attention networks
   - Vision Transformers

3. **`training_pipeline.py`** - Complete training framework:
   - Training loop with validation
   - Comprehensive metrics (accuracy, precision, recall, F1, AUC, MAE, R², etc.)
   - Early stopping and model checkpointing
   - Mixed precision training
   - Gradient clipping
   - TensorBoard logging

4. **`complete_example.py`** - Working examples:
   - Binary classification
   - Regression (age prediction)
   - Multimodal learning
   - Inference examples

## 🚀 Quick Start

### Installation

```bash
# Create virtual environment
python -m venv dl_env
source dl_env/bin/activate

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install numpy pandas scikit-learn opencv-python Pillow albumentations \
    scikit-image nibabel SimpleITK matplotlib tensorboard tqdm
```

### Example 1: Image Classification

```python
from image_preprocessing_pipeline import (
    PreprocessingConfig, ImageFormat, NormalizationMethod,
    MedicalImageDataset, DataSplitter
)
from multimodal_models import create_model
from training_pipeline import Trainer, EarlyStopping, ModelCheckpoint

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd

# Configuration
config = PreprocessingConfig(
    input_dir='/path/to/images',
    output_dir='./processed',
    image_format=ImageFormat.NIFTI,
    target_size=(224, 224, 1),
    normalization=NormalizationMethod.ZSCORE,
    augmentation_enabled=True
)

# Load and split data
data_df = pd.read_csv('metadata.csv')
splits = DataSplitter.subject_level_split(
    data_df, 'subject_id', 'label', test_size=0.15, val_size=0.15
)

# Create datasets
train_dataset = MedicalImageDataset(splits['train'], config, 'train')
val_dataset = MedicalImageDataset(splits['val'], config, 'val')

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Create model
model = create_model(
    'resnet_classifier',
    num_classes=2,
    resnet_version='resnet34',
    pretrained=True,
    in_channels=1
)

# Train
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=nn.CrossEntropyLoss(),
    optimizer=optim.AdamW(model.parameters(), lr=0.001),
    device='cuda',
    task_type='classification'
)

history = trainer.fit(
    num_epochs=50,
    early_stopping=EarlyStopping(patience=10),
    model_checkpoint=ModelCheckpoint('./best_model.pth')
)
```

### Example 2: Multimodal Learning (Image + Clinical Data)

```python
from image_preprocessing_pipeline import MultimodalDataset

# Define clinical features
clinical_features = ['age', 'sex', 'APOE4', 'MMSE']

# Create multimodal datasets
train_dataset = MultimodalDataset(
    splits['train'], config, clinical_features, 'train'
)

# Create multimodal model
model = create_model(
    'multimodal_fusion',
    num_classes=2,
    num_clinical_features=4,
    fusion_method='concat'
)

# Train (same as before)
```

## 📚 Key Features

### Preprocessing
- ✅ Multiple image formats (Medical: NIfTI, DICOM; Standard: PNG, JPG, TIFF)
- ✅ N4 bias field correction for MRI
- ✅ Skull stripping / brain extraction
- ✅ Image registration to templates
- ✅ Comprehensive intensity normalization
- ✅ Advanced data augmentation
- ✅ 3D to 2D slice extraction

### Models
- ✅ ResNet (18/34/50/101/152) for classification and regression
- ✅ EfficientNet (B0-B7)
- ✅ Custom CNN architectures
- ✅ Multimodal fusion (image + tabular data)
- ✅ Attention mechanisms for interpretability
- ✅ Vision Transformers

### Training
- ✅ Automatic mixed precision training
- ✅ Gradient clipping
- ✅ Learning rate scheduling
- ✅ Early stopping
- ✅ Model checkpointing
- ✅ Comprehensive metrics
- ✅ TensorBoard logging
- ✅ Cross-validation support

## 🔧 Configuration Options

### PreprocessingConfig

```python
config = PreprocessingConfig(
    input_dir='/path/to/input',
    output_dir='/path/to/output',
    image_format=ImageFormat.NIFTI,        # or PNG, JPG, DICOM
    target_size=(224, 224, 1),             # (H, W, C)
    target_spacing=(1.0, 1.0, 1.0),        # For medical images
    normalization=NormalizationMethod.ZSCORE,  # or MINMAX, PERCENTILE, CLAHE
    apply_bias_correction=True,            # For MRI
    apply_skull_stripping=True,            # For brain MRI
    augmentation_enabled=True,
    min_brain_ratio=0.1,
    num_workers=4
)
```

### Model Creation

```python
# Classification
model = create_model(
    'resnet_classifier',
    num_classes=2,
    resnet_version='resnet34',  # 18, 34, 50, 101, 152
    pretrained=True,
    in_channels=1,
    dropout_rate=0.5
)

# Regression
model = create_model(
    'resnet_regressor',
    resnet_version='resnet34',
    pretrained=True
)

# Multimodal
model = create_model(
    'multimodal_fusion',
    num_classes=2,
    num_clinical_features=5,
    fusion_method='concat'  # or 'add', 'multiply'
)
```

## 📊 Metrics

The training pipeline automatically calculates:

**Classification:**
- Accuracy, Precision, Recall, F1 Score
- AUC-ROC
- Confusion Matrix

**Regression:**
- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² Score
- MAPE (Mean Absolute Percentage Error)

## 💡 Advanced Usage

### Custom Augmentation

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

custom_aug = A.Compose([
    A.Rotate(limit=20, p=0.5),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.Resize(224, 224),
    A.Normalize(mean=[0.5], std=[0.5]),
    ToTensorV2(),
])

dataset = MedicalImageDataset(df, config, 'train', transform=custom_aug)
```

### Cross-Validation

```python
folds = DataSplitter.create_k_folds(
    data_df,
    stratify_column='label',
    n_folds=5
)

for fold, (train_df, val_df) in enumerate(folds):
    # Train model on this fold
    ...
```

### Monitor with TensorBoard

```bash
tensorboard --logdir ./logs
# Open http://localhost:6006 in browser
```

## 🎯 Use Cases

This pipeline is perfect for:

- **Medical Image Classification** (disease diagnosis, lesion detection)
- **Brain Age Prediction** (regression from MRI scans)
- **Multimodal Clinical Decision Support** (combining imaging with clinical data)
- **Transfer Learning** on medical images
- **Research Projects** requiring robust preprocessing and training

## 🐛 Troubleshooting

### Out of Memory

```python
# Reduce batch size
train_loader = DataLoader(dataset, batch_size=16)

# Use mixed precision (enabled by default)
trainer = Trainer(..., mixed_precision=True)

# Reduce image size
config = PreprocessingConfig(..., target_size=(128, 128, 1))
```

### Overfitting

```python
# Increase dropout
model = create_model(..., dropout_rate=0.7)

# Add weight decay
optimizer = optim.AdamW(model.parameters(), weight_decay=0.01)

# Use early stopping
early_stopping = EarlyStopping(patience=10)
```

## 📖 Documentation

Each module is extensively documented with:
- Detailed docstrings for all classes and methods
- Type hints for better code clarity
- Inline comments explaining complex operations
- Usage examples

## 🤝 Support

This pipeline was created for the medical imaging community. Feel free to:
- Modify and extend for your specific use case
- Report issues or suggest improvements
- Share your results and experiences

## 📝 License

MIT License - feel free to use in your research and commercial projects

## 🙏 Acknowledgments

Built with:
- PyTorch
- Albumentations
- SimpleITK & NiBabel
- scikit-learn
- OpenCV

---

**Created**: November 2025  
**Version**: 1.0.0  
**Author**: Medical Imaging Team
