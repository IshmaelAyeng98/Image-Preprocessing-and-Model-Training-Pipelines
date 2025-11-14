"""
Complete End-to-End Example
============================

This script demonstrates the complete workflow from data preprocessing
to model training and evaluation for both classification and regression tasks.

Includes:
- Data loading and preprocessing
- Model creation
- Training with callbacks
- Evaluation
- Inference
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Import our custom modules
from image_preprocessing_pipeline import (
    PreprocessingConfig, ImageFormat, NormalizationMethod,
    MedicalImageDataset, MultimodalDataset, DataSplitter,
    PreprocessingPipeline
)

from multimodal_models import (
    create_model, ResNetClassifier, ResNetRegressor,
    MultimodalFusionNetwork
)

from training_pipeline import (
    Trainer, EarlyStopping, ModelCheckpoint
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# EXAMPLE 1: IMAGE CLASSIFICATION (BINARY)
# ============================================================================

def example_binary_classification():
    """
    Example: Binary classification of brain MRI scans
    (e.g., Alzheimer's Disease vs Control)
    """
    logger.info("=" * 80)
    logger.info("EXAMPLE 1: BINARY CLASSIFICATION")
    logger.info("=" * 80)
    
    # ========================================
    # 1. Configuration
    # ========================================
    config = PreprocessingConfig(
        input_dir='/path/to/raw/images',
        output_dir='./processed_data/classification',
        image_format=ImageFormat.NIFTI,
        target_size=(224, 224, 1),
        target_spacing=(1.0, 1.0, 1.0),
        normalization=NormalizationMethod.ZSCORE,
        apply_bias_correction=True,
        apply_skull_stripping=True,
        augmentation_enabled=True,
        num_workers=4
    )
    
    # ========================================
    # 2. Load and Split Data
    # ========================================
    # Load metadata (assumes CSV with columns: subject_id, image_path, label, age, sex)
    data_df = pd.read_csv('/path/to/metadata.csv')
    
    # Subject-level split to prevent data leakage
    splits = DataSplitter.subject_level_split(
        data_df,
        subject_column='subject_id',
        stratify_column='label',
        test_size=0.15,
        val_size=0.15,
        random_state=42
    )
    
    train_df = splits['train']
    val_df = splits['val']
    test_df = splits['test']
    
    logger.info(f"Train samples: {len(train_df)}")
    logger.info(f"Val samples: {len(val_df)}")
    logger.info(f"Test samples: {len(test_df)}")
    
    # ========================================
    # 3. Create Datasets and DataLoaders
    # ========================================
    train_dataset = MedicalImageDataset(train_df, config, split='train')
    val_dataset = MedicalImageDataset(val_df, config, split='val')
    test_dataset = MedicalImageDataset(test_df, config, split='test')
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # ========================================
    # 4. Create Model
    # ========================================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    model = create_model(
        model_type='resnet_classifier',
        num_classes=2,  # Binary classification
        resnet_version='resnet34',
        pretrained=True,
        in_channels=1,  # Grayscale MRI
        dropout_rate=0.5
    )
    
    # ========================================
    # 5. Setup Training
    # ========================================
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=50, eta_min=1e-6
    )
    
    # Callbacks
    early_stopping = EarlyStopping(
        patience=15,
        mode='min',
        verbose=True
    )
    
    model_checkpoint = ModelCheckpoint(
        filepath='./checkpoints/best_model_classification.pth',
        monitor='val_loss',
        mode='min',
        save_best_only=True,
        verbose=True
    )
    
    # ========================================
    # 6. Train Model
    # ========================================
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        task_type='classification',
        num_classes=2,
        mixed_precision=True,
        gradient_clip_val=1.0,
        log_dir='./logs/classification',
        checkpoint_dir='./checkpoints/classification'
    )
    
    history = trainer.fit(
        num_epochs=100,
        early_stopping=early_stopping,
        model_checkpoint=model_checkpoint
    )
    
    # ========================================
    # 7. Evaluate on Test Set
    # ========================================
    logger.info("\nEvaluating on test set...")
    
    # Load best model
    checkpoint = torch.load('./checkpoints/best_model_classification.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    test_metrics = trainer.validate_epoch(epoch=0)  # Use validation method for test
    
    logger.info("\nTest Set Results:")
    logger.info(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {test_metrics['precision']:.4f}")
    logger.info(f"  Recall: {test_metrics['recall']:.4f}")
    logger.info(f"  F1 Score: {test_metrics['f1']:.4f}")
    logger.info(f"  AUC: {test_metrics.get('auc', 'N/A'):.4f}")
    
    return model, history


# ============================================================================
# EXAMPLE 2: REGRESSION (AGE PREDICTION)
# ============================================================================

def example_regression():
    """
    Example: Brain age prediction from MRI scans
    """
    logger.info("=" * 80)
    logger.info("EXAMPLE 2: REGRESSION (AGE PREDICTION)")
    logger.info("=" * 80)
    
    # ========================================
    # 1. Configuration
    # ========================================
    config = PreprocessingConfig(
        input_dir='/path/to/raw/images',
        output_dir='./processed_data/regression',
        image_format=ImageFormat.NIFTI,
        target_size=(224, 224, 1),
        target_spacing=(1.0, 1.0, 1.0),
        normalization=NormalizationMethod.ZSCORE,
        apply_bias_correction=True,
        apply_skull_stripping=True,
        augmentation_enabled=True,
        num_workers=4
    )
    
    # ========================================
    # 2. Load and Split Data
    # ========================================
    data_df = pd.read_csv('/path/to/metadata_with_age.csv')
    
    # For regression, we'll use the age column as the label
    # Create age bins for stratification
    data_df['age_bin'] = pd.qcut(data_df['age'], q=5, labels=False)
    
    splits = DataSplitter.subject_level_split(
        data_df,
        subject_column='subject_id',
        stratify_column='age_bin',  # Stratify by age bins
        test_size=0.15,
        val_size=0.15,
        random_state=42
    )
    
    train_df = splits['train']
    val_df = splits['val']
    test_df = splits['test']
    
    # Rename 'age' to 'label' for consistency with dataset class
    for df in [train_df, val_df, test_df]:
        df['label'] = df['age']
    
    # ========================================
    # 3. Create Datasets and DataLoaders
    # ========================================
    train_dataset = MedicalImageDataset(train_df, config, split='train')
    val_dataset = MedicalImageDataset(val_df, config, split='val')
    test_dataset = MedicalImageDataset(test_df, config, split='test')
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # ========================================
    # 4. Create Model
    # ========================================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = create_model(
        model_type='resnet_regressor',
        num_classes=1,  # Not used for regression
        resnet_version='resnet34',
        pretrained=True,
        in_channels=1,
        dropout_rate=0.5
    )
    
    # ========================================
    # 5. Setup Training
    # ========================================
    criterion = nn.SmoothL1Loss()  # Less sensitive to outliers than MSE
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    early_stopping = EarlyStopping(patience=15, mode='min', verbose=True)
    model_checkpoint = ModelCheckpoint(
        filepath='./checkpoints/best_model_regression.pth',
        monitor='val_loss',
        mode='min',
        save_best_only=True,
        verbose=True
    )
    
    # ========================================
    # 6. Train Model
    # ========================================
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        task_type='regression',
        mixed_precision=True,
        gradient_clip_val=1.0,
        log_dir='./logs/regression',
        checkpoint_dir='./checkpoints/regression'
    )
    
    history = trainer.fit(
        num_epochs=100,
        early_stopping=early_stopping,
        model_checkpoint=model_checkpoint
    )
    
    # ========================================
    # 7. Evaluate on Test Set
    # ========================================
    logger.info("\nEvaluating on test set...")
    
    checkpoint = torch.load('./checkpoints/best_model_regression.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = trainer.validate_epoch(epoch=0)
    
    logger.info("\nTest Set Results:")
    logger.info(f"  MAE: {test_metrics['mae']:.2f} years")
    logger.info(f"  RMSE: {test_metrics['rmse']:.2f} years")
    logger.info(f"  R²: {test_metrics['r2']:.4f}")
    
    return model, history


# ============================================================================
# EXAMPLE 3: MULTIMODAL LEARNING (IMAGE + CLINICAL DATA)
# ============================================================================

def example_multimodal():
    """
    Example: Disease classification using both MRI scans and clinical data
    """
    logger.info("=" * 80)
    logger.info("EXAMPLE 3: MULTIMODAL LEARNING")
    logger.info("=" * 80)
    
    # ========================================
    # 1. Configuration
    # ========================================
    clinical_features = ['age', 'sex', 'APOE4', 'MMSE', 'education_years']
    
    config = PreprocessingConfig(
        input_dir='/path/to/raw/images',
        output_dir='./processed_data/multimodal',
        image_format=ImageFormat.NIFTI,
        target_size=(224, 224, 1),
        normalization=NormalizationMethod.ZSCORE,
        apply_bias_correction=True,
        augmentation_enabled=True,
        use_clinical_data=True,
        clinical_features=clinical_features,
        num_workers=4
    )
    
    # ========================================
    # 2. Load and Split Data
    # ========================================
    data_df = pd.read_csv('/path/to/metadata_with_clinical.csv')
    
    # Handle categorical variables (e.g., sex)
    data_df['sex'] = data_df['sex'].map({'M': 0, 'F': 1})
    
    splits = DataSplitter.subject_level_split(
        data_df,
        subject_column='subject_id',
        stratify_column='label',
        test_size=0.15,
        val_size=0.15,
        random_state=42
    )
    
    train_df = splits['train']
    val_df = splits['val']
    test_df = splits['test']
    
    # ========================================
    # 3. Create Multimodal Datasets
    # ========================================
    train_dataset = MultimodalDataset(
        train_df, config, clinical_features, split='train'
    )
    
    # Use the same scaler for validation and test sets
    val_dataset = MultimodalDataset(
        val_df, config, clinical_features, split='val',
        scaler=train_dataset.scaler
    )
    
    test_dataset = MultimodalDataset(
        test_df, config, clinical_features, split='test',
        scaler=train_dataset.scaler
    )
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # ========================================
    # 4. Create Multimodal Model
    # ========================================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = create_model(
        model_type='multimodal_fusion',
        num_classes=2,
        num_clinical_features=len(clinical_features),
        image_encoder='resnet34',
        pretrained=True,
        in_channels=1,
        dropout_rate=0.5,
        fusion_method='concat'  # or 'add', 'multiply'
    )
    
    # ========================================
    # 5. Setup and Train
    # ========================================
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    
    early_stopping = EarlyStopping(patience=15, mode='min', verbose=True)
    model_checkpoint = ModelCheckpoint(
        filepath='./checkpoints/best_model_multimodal.pth',
        monitor='val_loss',
        mode='min',
        save_best_only=True,
        verbose=True
    )
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        task_type='classification',
        num_classes=2,
        mixed_precision=True,
        gradient_clip_val=1.0,
        log_dir='./logs/multimodal',
        checkpoint_dir='./checkpoints/multimodal'
    )
    
    history = trainer.fit(
        num_epochs=100,
        early_stopping=early_stopping,
        model_checkpoint=model_checkpoint
    )
    
    # ========================================
    # 6. Evaluate
    # ========================================
    checkpoint = torch.load('./checkpoints/best_model_multimodal.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = trainer.validate_epoch(epoch=0)
    
    logger.info("\nMultimodal Test Set Results:")
    logger.info(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    logger.info(f"  F1 Score: {test_metrics['f1']:.4f}")
    logger.info(f"  AUC: {test_metrics.get('auc', 'N/A'):.4f}")
    
    return model, history


# ============================================================================
# INFERENCE FUNCTION
# ============================================================================

def inference_example(model_path: str, image_path: str, device: str = 'cuda'):
    """
    Example inference on a single image
    
    Args:
        model_path: Path to saved model checkpoint
        image_path: Path to input image
        device: Device to use
    """
    logger.info("=" * 80)
    logger.info("INFERENCE EXAMPLE")
    logger.info("=" * 80)
    
    # Load model
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # Create model (adjust parameters as needed)
    model = create_model(
        model_type='resnet_classifier',
        num_classes=2,
        resnet_version='resnet34',
        in_channels=1
    )
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Load and preprocess image
    from image_preprocessing_pipeline import ImageLoader, IntensityNormalizer, ImageResampler
    import nibabel as nib
    
    image_data, metadata = ImageLoader.load_nifti(image_path)
    
    # Preprocess
    image_data = IntensityNormalizer.zscore_normalize(image_data)
    image_data = ImageResampler.resize_2d(image_data[:, :, image_data.shape[2]//2], (224, 224))
    
    # Convert to tensor
    image_tensor = torch.FloatTensor(image_data).unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
    image_tensor = image_tensor.to(device)
    
    # Inference
    with torch.no_grad():
        output = model(image_tensor)
        probs = torch.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1)
    
    logger.info(f"\nPrediction: Class {pred_class.item()}")
    logger.info(f"Probabilities: {probs.cpu().numpy()}")
    
    return pred_class.item(), probs.cpu().numpy()


# ============================================================================
# MAIN
# ============================================================================

def main():
    """
    Main function to run examples
    """
    # Run examples (uncomment the one you want to run)
    
    # Example 1: Binary Classification
    # model, history = example_binary_classification()
    
    # Example 2: Regression
    # model, history = example_regression()
    
    # Example 3: Multimodal Learning
    # model, history = example_multimodal()
    
    # Inference example
    # pred, probs = inference_example(
    #     model_path='./checkpoints/best_model_classification.pth',
    #     image_path='/path/to/test/image.nii.gz'
    # )
    
    logger.info("\nAll examples completed!")


if __name__ == "__main__":
    main()
