#==============================================================================
# Instituto de Información Estadística y Geografíca de Jalisco (2026)
# Authors: Abraham Sánchez, Ulises Moya, Alejandro Zarate, Héctor Moreno
# Description:
#   In this project, we present a comprehensive approach that integrates
#   various parcel segmentation techniques with time-series models to analyze
#   and classify the temporal patterns of diverse agricultural crops in
#   Jalisco, Mexico. Our focus encompasses seven key crop classes: Avocado,
#   Agave, Corn grain, Citrus fruits, Banana, Sugarcane, and Mango. By
#   leveraging advanced segmentation methods, we aim to accurately delineate
#   agricultural parcels, which will serve as the foundation for applying
#   time-series models.
#
# License: MIT
#==============================================================================

import os
import numpy as np

from torch.utils.data import Dataset
from transformers import SegformerImageProcessor, BatchFeature
from albumentations import Compose


class SegFormerDataset(Dataset):
    """Dataset for semantic segmentation with image-mask pairs.

    Loads numpy arrays of satellite images and corresponding segmentation masks,
    applies augmentations, and processes them using SegformerImageProcessor.
    """

    def __init__(
            self,
            root: str,
            image_processor: SegformerImageProcessor,
            transforms: Compose
        ) -> None:
        """Initialize SegFormer dataset.

        Args:
            root (str): Root directory containing 'images' and 'masks' subdirectories with numpy files.
            image_processor (SegformerImageProcessor): Hugging Face processor for image normalization.
            transforms (Compose): Albumentations augmentation pipeline.
        """
        super().__init__()
        self.root = root
        self.image_processor = image_processor
        self.transforms = transforms
        self.images = os.listdir(path=os.path.join(root, 'masks'))

    def __getitem__(self, idx: int) -> BatchFeature:
        """Get image-mask pair with augmentations and processing.

        Args:
            idx (int): Index of the sample.

        Returns:
            BatchFeature: Processed image and segmentation map batch as torch tensors.
        """
        filename = self.images[idx]
        image = np.load(os.path.join(self.root, 'images', filename))
        mask = np.load(os.path.join(self.root, 'masks', filename))
        transform = self.transforms(image=image, mask=mask)
        image, mask = transform['image'], transform['mask']
        processor = self.image_processor(image, segmentation_maps=mask, return_tensors='pt')
        for k,v in processor.items():
            processor[k] = np.squeeze(v)
        return processor

    def __len__(self) -> int:
        """Return the total number of image-mask pairs.

        Returns:
            int: Number of samples in the dataset.
        """
        return len(self.images)
