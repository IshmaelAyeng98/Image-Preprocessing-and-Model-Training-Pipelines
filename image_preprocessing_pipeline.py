"""
Complete Image Preprocessing Pipeline for Deep Learning
========================================================

This module provides a comprehensive, production-ready preprocessing pipeline
for image-based deep learning tasks including:
- Classification tasks
- Regression/Prediction tasks
- Multimodal learning (combining images with tabular/text data)

Author: Medical Imaging Team
Date: November 2025
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional, Union, Callable
from pathlib import Path
import logging
from dataclasses import dataclass
from enum import Enum

# Core image processing libraries
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Medical imaging specific
import nibabel as nib
import SimpleITK as sitk
from scipy import ndimage
from skimage import exposure, filters, morphology

# Deep learning frameworks
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# Machine learning utilities
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder


# ============================================================================
# CONFIGURATION AND LOGGING SETUP
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ImageFormat(Enum):
    """Supported image formats"""
    NIFTI = "nifti"  # Medical imaging format (.nii, .nii.gz)
    DICOM = "dicom"  # DICOM medical format
    PNG = "png"
    JPG = "jpg"
    TIFF = "tiff"
    NPY = "npy"  # NumPy arrays


class NormalizationMethod(Enum):
    """Normalization strategies"""
    ZSCORE = "zscore"  # (x - mean) / std
    MINMAX = "minmax"  # (x - min) / (max - min)
    PERCENTILE = "percentile"  # Clip and normalize by percentiles
    CLAHE = "clahe"  # Contrast Limited Adaptive Histogram Equalization
    HISTOGRAM_MATCHING = "histogram_matching"
    NONE = "none"


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing pipeline"""
    # Input/Output
    input_dir: str
    output_dir: str
    image_format: ImageFormat = ImageFormat.NIFTI
    
    # Image dimensions
    target_size: Tuple[int, int, int] = (224, 224, 1)  # (H, W, C) or (H, W, D) for 3D
    target_spacing: Optional[Tuple[float, ...]] = None  # For medical images
    
    # Preprocessing steps
    normalization: NormalizationMethod = NormalizationMethod.ZSCORE
    apply_bias_correction: bool = True  # For MRI
    apply_skull_stripping: bool = False  # For brain MRI
    apply_registration: bool = False  # Align to template
    
    # Data augmentation (for training)
    augmentation_enabled: bool = True
    augmentation_probability: float = 0.5
    
    # Quality control
    min_brain_ratio: float = 0.1  # Minimum brain tissue ratio
    clip_percentiles: Tuple[float, float] = (1, 99)
    
    # Performance
    num_workers: int = 4
    cache_preprocessed: bool = True
    
    # Multimodal
    use_clinical_data: bool = False
    clinical_features: Optional[List[str]] = None


# ============================================================================
# CORE PREPROCESSING FUNCTIONS
# ============================================================================

class ImageLoader:
    """Handles loading of various image formats"""
    
    @staticmethod
    def load_nifti(filepath: str) -> Tuple[np.ndarray, Dict]:
        """
        Load NIfTI format medical images
        
        Args:
            filepath: Path to .nii or .nii.gz file
            
        Returns:
            image_data: NumPy array of image data
            metadata: Dictionary containing spacing, affine, header info
        """
        try:
            nii_img = nib.load(filepath)
            image_data = nii_img.get_fdata()
            
            metadata = {
                'affine': nii_img.affine,
                'header': nii_img.header,
                'spacing': nii_img.header.get_zooms(),
                'shape': image_data.shape
            }
            
            logger.info(f"Loaded NIfTI: {filepath}, shape: {image_data.shape}")
            return image_data, metadata
            
        except Exception as e:
            logger.error(f"Error loading NIfTI file {filepath}: {e}")
            raise
    
    @staticmethod
    def load_dicom_series(directory: str) -> Tuple[np.ndarray, Dict]:
        """
        Load DICOM series from directory
        
        Args:
            directory: Path to directory containing DICOM files
            
        Returns:
            image_data: 3D NumPy array
            metadata: Dictionary with DICOM metadata
        """
        try:
            reader = sitk.ImageSeriesReader()
            dicom_names = reader.GetGDCMSeriesFileNames(directory)
            reader.SetFileNames(dicom_names)
            image = reader.Execute()
            
            image_data = sitk.GetArrayFromImage(image)
            
            metadata = {
                'spacing': image.GetSpacing(),
                'origin': image.GetOrigin(),
                'direction': image.GetDirection(),
                'shape': image_data.shape
            }
            
            logger.info(f"Loaded DICOM series: {directory}, shape: {image_data.shape}")
            return image_data, metadata
            
        except Exception as e:
            logger.error(f"Error loading DICOM series {directory}: {e}")
            raise
    
    @staticmethod
    def load_standard_image(filepath: str) -> np.ndarray:
        """
        Load standard image formats (PNG, JPG, TIFF)
        
        Args:
            filepath: Path to image file
            
        Returns:
            image_data: NumPy array
        """
        try:
            # Use OpenCV for better performance
            image = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
            
            if image is None:
                # Fallback to PIL
                image = np.array(Image.open(filepath))
            
            logger.info(f"Loaded image: {filepath}, shape: {image.shape}")
            return image
            
        except Exception as e:
            logger.error(f"Error loading image {filepath}: {e}")
            raise


class IntensityNormalizer:
    """Handles various intensity normalization methods"""
    
    @staticmethod
    def zscore_normalize(image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Z-score normalization: (x - mean) / std
        
        Args:
            image: Input image array
            mask: Optional binary mask to compute statistics only within mask
            
        Returns:
            Normalized image
        """
        if mask is not None:
            mean = np.mean(image[mask > 0])
            std = np.std(image[mask > 0])
        else:
            mean = np.mean(image)
            std = np.std(image)
        
        if std == 0:
            logger.warning("Standard deviation is zero, returning zeros")
            return np.zeros_like(image)
        
        normalized = (image - mean) / std
        
        # Clip to reasonable range to avoid extreme values
        normalized = np.clip(normalized, -5, 5)
        
        return normalized
    
    @staticmethod
    def minmax_normalize(image: np.ndarray, 
                        target_range: Tuple[float, float] = (0, 1)) -> np.ndarray:
        """
        Min-max normalization to target range
        
        Args:
            image: Input image array
            target_range: Target range (min, max)
            
        Returns:
            Normalized image
        """
        min_val = np.min(image)
        max_val = np.max(image)
        
        if max_val == min_val:
            logger.warning("Image has no intensity variation")
            return np.full_like(image, target_range[0])
        
        # Normalize to [0, 1]
        normalized = (image - min_val) / (max_val - min_val)
        
        # Scale to target range
        normalized = normalized * (target_range[1] - target_range[0]) + target_range[0]
        
        return normalized
    
    @staticmethod
    def percentile_normalize(image: np.ndarray,
                            percentiles: Tuple[float, float] = (1, 99)) -> np.ndarray:
        """
        Percentile-based normalization (robust to outliers)
        
        Args:
            image: Input image array
            percentiles: Lower and upper percentiles for clipping
            
        Returns:
            Normalized image
        """
        p_low, p_high = np.percentile(image, percentiles)
        
        # Clip intensities
        clipped = np.clip(image, p_low, p_high)
        
        # Normalize to [0, 1]
        if p_high > p_low:
            normalized = (clipped - p_low) / (p_high - p_low)
        else:
            normalized = np.zeros_like(clipped)
        
        return normalized
    
    @staticmethod
    def apply_clahe(image: np.ndarray, 
                    clip_limit: float = 2.0,
                    tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        Apply Contrast Limited Adaptive Histogram Equalization
        
        Args:
            image: Input image (2D)
            clip_limit: Threshold for contrast limiting
            tile_grid_size: Size of grid for histogram equalization
            
        Returns:
            Enhanced image
        """
        # Normalize to uint8 range for CLAHE
        normalized = IntensityNormalizer.minmax_normalize(image, (0, 255))
        normalized_uint8 = normalized.astype(np.uint8)
        
        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        enhanced = clahe.apply(normalized_uint8)
        
        # Convert back to float
        enhanced_float = enhanced.astype(np.float32) / 255.0
        
        return enhanced_float


class BiasFieldCorrector:
    """N4 Bias field correction for MRI images"""
    
    @staticmethod
    def n4_bias_correction(image: sitk.Image, 
                          mask: Optional[sitk.Image] = None,
                          num_iterations: List[int] = [50, 50, 30, 20]) -> sitk.Image:
        """
        Apply N4ITK bias field correction
        
        Args:
            image: SimpleITK image
            mask: Optional mask image
            num_iterations: Number of iterations per level
            
        Returns:
            Corrected SimpleITK image
        """
        try:
            corrector = sitk.N4BiasFieldCorrectionImageFilter()
            corrector.SetMaximumNumberOfIterations(num_iterations)
            corrector.SetConvergenceThreshold(0.001)
            
            if mask is not None:
                corrected = corrector.Execute(image, mask)
            else:
                corrected = corrector.Execute(image)
            
            logger.info("Applied N4 bias field correction")
            return corrected
            
        except Exception as e:
            logger.error(f"Error in bias field correction: {e}")
            return image


class ImageResampler:
    """Handles image resampling and resizing"""
    
    @staticmethod
    def resample_to_spacing(image: sitk.Image,
                           new_spacing: Tuple[float, ...],
                           interpolation: int = sitk.sitkLinear) -> sitk.Image:
        """
        Resample image to specified voxel spacing
        
        Args:
            image: SimpleITK image
            new_spacing: Target spacing in mm (e.g., (1.0, 1.0, 1.0))
            interpolation: Interpolation method (sitkLinear, sitkNearestNeighbor, sitkBSpline)
            
        Returns:
            Resampled image
        """
        original_spacing = image.GetSpacing()
        original_size = image.GetSize()
        
        # Calculate new size
        new_size = [
            int(round(original_size[i] * (original_spacing[i] / new_spacing[i])))
            for i in range(len(original_size))
        ]
        
        # Setup resampler
        resampler = sitk.ResampleImageFilter()
        resampler.SetOutputSpacing(new_spacing)
        resampler.SetSize(new_size)
        resampler.SetOutputDirection(image.GetDirection())
        resampler.SetOutputOrigin(image.GetOrigin())
        resampler.SetTransform(sitk.Transform())
        resampler.SetDefaultPixelValue(0)
        resampler.SetInterpolator(interpolation)
        
        resampled = resampler.Execute(image)
        
        logger.info(f"Resampled from {original_spacing} to {new_spacing}, "
                   f"size: {original_size} -> {new_size}")
        
        return resampled
    
    @staticmethod
    def resize_2d(image: np.ndarray,
                  target_size: Tuple[int, int],
                  interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """
        Resize 2D image
        
        Args:
            image: Input 2D array
            target_size: Target (height, width)
            interpolation: OpenCV interpolation method
            
        Returns:
            Resized image
        """
        resized = cv2.resize(image, (target_size[1], target_size[0]), 
                            interpolation=interpolation)
        return resized
    
    @staticmethod
    def resize_3d(volume: np.ndarray,
                  target_size: Tuple[int, int, int],
                  order: int = 1) -> np.ndarray:
        """
        Resize 3D volume using scipy
        
        Args:
            volume: Input 3D array
            target_size: Target (depth, height, width)
            order: Interpolation order (0=nearest, 1=linear, 3=cubic)
            
        Returns:
            Resized volume
        """
        zoom_factors = [
            target_size[i] / volume.shape[i] 
            for i in range(3)
        ]
        
        resized = ndimage.zoom(volume, zoom_factors, order=order)
        
        return resized


class SkullStripper:
    """Brain extraction/skull stripping methods"""
    
    @staticmethod
    def simple_threshold_mask(image: np.ndarray,
                             threshold_percentile: float = 10) -> np.ndarray:
        """
        Simple intensity-based brain mask
        
        Args:
            image: Input brain image
            threshold_percentile: Percentile for thresholding
            
        Returns:
            Binary mask
        """
        threshold = np.percentile(image, threshold_percentile)
        mask = image > threshold
        
        # Morphological operations to clean up mask
        mask = ndimage.binary_fill_holes(mask)
        mask = morphology.remove_small_objects(mask, min_size=1000)
        
        return mask.astype(np.uint8)
    
    @staticmethod
    def otsu_threshold_mask(image: np.ndarray) -> np.ndarray:
        """
        Otsu thresholding for brain extraction
        
        Args:
            image: Input brain image
            
        Returns:
            Binary mask
        """
        # Normalize to uint8
        image_uint8 = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
        
        # Apply Otsu thresholding
        threshold = filters.threshold_otsu(image_uint8)
        mask = image_uint8 > threshold
        
        # Clean up
        mask = ndimage.binary_fill_holes(mask)
        mask = morphology.remove_small_objects(mask, min_size=1000)
        
        return mask.astype(np.uint8)


# ============================================================================
# DATA AUGMENTATION
# ============================================================================

class AugmentationPipeline:
    """Comprehensive augmentation strategies for medical and natural images"""
    
    @staticmethod
    def get_training_augmentation_2d(image_size: Tuple[int, int],
                                     intensity_aug: bool = True,
                                     geometric_aug: bool = True,
                                     advanced_aug: bool = False):
        """
        Get augmentation pipeline for 2D images (training)
        
        Args:
            image_size: Target (height, width)
            intensity_aug: Enable intensity augmentations
            geometric_aug: Enable geometric augmentations
            advanced_aug: Enable advanced augmentations
            
        Returns:
            Albumentations composition
        """
        augmentations = []
        
        # Geometric augmentations
        if geometric_aug:
            augmentations.extend([
                A.Rotate(limit=15, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.1,
                    rotate_limit=15,
                    p=0.5
                ),
                A.ElasticTransform(p=0.3),
                A.GridDistortion(p=0.3),
            ])
        
        # Intensity augmentations
        if intensity_aug:
            augmentations.extend([
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.RandomGamma(gamma_limit=(80, 120), p=0.5),
                A.GaussNoise(var_limit=(10, 50), p=0.3),
                A.GaussianBlur(blur_limit=(3, 5), p=0.3),
            ])
        
        # Advanced augmentations
        if advanced_aug:
            augmentations.extend([
                A.CoarseDropout(
                    max_holes=8,
                    max_height=16,
                    max_width=16,
                    p=0.3
                ),
                A.CLAHE(clip_limit=2.0, p=0.3),
            ])
        
        # Final resize and normalization
        augmentations.extend([
            A.Resize(image_size[0], image_size[1]),
            A.Normalize(mean=[0.5], std=[0.5]),
            ToTensorV2(),
        ])
        
        return A.Compose(augmentations)
    
    @staticmethod
    def get_validation_transform_2d(image_size: Tuple[int, int]):
        """
        Get transform pipeline for validation/test (no augmentation)
        
        Args:
            image_size: Target (height, width)
            
        Returns:
            Albumentations composition
        """
        return A.Compose([
            A.Resize(image_size[0], image_size[1]),
            A.Normalize(mean=[0.5], std=[0.5]),
            ToTensorV2(),
        ])


# ============================================================================
# DATASET CLASSES
# ============================================================================

class MedicalImageDataset(Dataset):
    """PyTorch Dataset for medical images with preprocessing"""
    
    def __init__(self,
                 data_df: pd.DataFrame,
                 config: PreprocessingConfig,
                 split: str = 'train',
                 transform: Optional[Callable] = None):
        """
        Initialize dataset
        
        Args:
            data_df: DataFrame with image paths and labels
            config: Preprocessing configuration
            split: 'train', 'val', or 'test'
            transform: Optional transform function
        """
        self.data_df = data_df
        self.config = config
        self.split = split
        self.transform = transform
        
        # Setup augmentation
        if split == 'train' and config.augmentation_enabled:
            self.augmentation = AugmentationPipeline.get_training_augmentation_2d(
                config.target_size[:2]
            )
        else:
            self.augmentation = AugmentationPipeline.get_validation_transform_2d(
                config.target_size[:2]
            )
        
        logger.info(f"Initialized dataset with {len(self.data_df)} samples ({split})")
    
    def __len__(self) -> int:
        return len(self.data_df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Get item from dataset
        
        Returns:
            image: Preprocessed image tensor
            label: Label tensor
            metadata: Dictionary with additional information
        """
        row = self.data_df.iloc[idx]
        
        # Load image
        image_path = row['image_path']
        
        if self.config.image_format == ImageFormat.NIFTI:
            image_data, metadata = ImageLoader.load_nifti(image_path)
        else:
            image_data = ImageLoader.load_standard_image(image_path)
            metadata = {}
        
        # Preprocess
        image_data = self._preprocess_image(image_data)
        
        # Apply augmentation
        if self.augmentation:
            # Ensure image is 2D for albumentations
            if image_data.ndim == 3 and image_data.shape[2] == 1:
                image_data = image_data.squeeze(2)
            
            augmented = self.augmentation(image=image_data)
            image_tensor = augmented['image']
        else:
            image_tensor = torch.FloatTensor(image_data)
        
        # Get label
        label = torch.tensor(row['label'], dtype=torch.long)
        
        # Additional metadata
        metadata.update({
            'image_id': row.get('image_id', idx),
            'subject_id': row.get('subject_id', ''),
        })
        
        return image_tensor, label, metadata
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Apply preprocessing steps"""
        
        # Normalization
        if self.config.normalization == NormalizationMethod.ZSCORE:
            image = IntensityNormalizer.zscore_normalize(image)
        elif self.config.normalization == NormalizationMethod.MINMAX:
            image = IntensityNormalizer.minmax_normalize(image)
        elif self.config.normalization == NormalizationMethod.PERCENTILE:
            image = IntensityNormalizer.percentile_normalize(
                image, self.config.clip_percentiles
            )
        elif self.config.normalization == NormalizationMethod.CLAHE:
            if image.ndim == 2:
                image = IntensityNormalizer.apply_clahe(image)
        
        # Resize if needed
        if image.shape[:2] != self.config.target_size[:2]:
            image = ImageResampler.resize_2d(image, self.config.target_size[:2])
        
        # Add channel dimension if needed
        if image.ndim == 2:
            image = np.expand_dims(image, axis=-1)
        
        return image


# ============================================================================
# COMPLETE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    logger.info("Image Preprocessing Pipeline Ready")
