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

from lightning import LightningDataModule
from torch.utils.data import DataLoader
from augmentation import (
    segformer_train_transform,
    segformer_valid_transform
)
from transformers import SegformerImageProcessor
from datasets.segdataset import SegFormerDataset


class SegDataModule(LightningDataModule):
    """PyTorch Lightning DataModule for SegFormer semantic segmentation.

    Handles loading and preprocessing of training, validation, and test datasets
    for parcel boundary segmentation. Applies appropriate augmentations and uses
    Hugging Face SegformerImageProcessor for consistent image processing.
    """

    def __init__(
            self,
            data_path: str,
            batch_size: int,
            workers: int,
            input_size: int=256,
        ) -> None:
        """Initialize SegFormer DataModule.

        Args:
            data_path (str): Base directory containing train/validation/test subdirectories.
            batch_size (int): Batch size for DataLoaders.
            workers (int): Number of workers for parallel data loading.
            input_size (int, optional): Size of input images after resizing. Default is 256.
        """
        super().__init__()
        self.save_hyperparameters()
        self.data_path = data_path
        self.batch_size = batch_size
        self.workers = workers
        self.input_size = input_size

    def setup(self, stage: str) -> None:
        """Create datasets and dataloaders for training, validation, and testing.

        Args:
            stage (str): Training stage identifier (used by Lightning framework).
        """
        image_processor = SegformerImageProcessor(do_reduce_labels=False)
        train_dataset = SegFormerDataset(
            root=os.path.join(self.data_path, 'train'), image_processor=image_processor,
            transforms=segformer_train_transform(size=self.input_size)
        )
        self.train_loader = DataLoader(
            dataset=train_dataset, batch_size=self.batch_size,
            num_workers=self.workers, shuffle=True
        )
        val_dataset = SegFormerDataset(
            root=os.path.join(self.data_path, 'validation'), image_processor=image_processor,
            transforms=segformer_valid_transform(size=self.input_size)
        )
        self.val_loader = DataLoader(
            dataset=val_dataset, batch_size=self.batch_size,
            num_workers=self.workers
        )
        test_dataset = SegFormerDataset(
            root=os.path.join(self.data_path, 'test'), image_processor=image_processor,
            transforms=segformer_valid_transform(size=self.input_size)
        )
        self.test_loader = DataLoader(
            dataset=test_dataset, batch_size=self.batch_size,
            num_workers=self.workers
        )

    def train_dataloader(self) -> DataLoader:
        """Return training DataLoader with shuffling and augmentations.

        Returns:
            DataLoader: Training data loader.
        """
        return self.train_loader

    def val_dataloader(self) -> DataLoader:
        """Return validation DataLoader without shuffling.

        Returns:
            DataLoader: Validation data loader.
        """
        return self.val_loader

    def test_dataloader(self) -> DataLoader:
        """Return test DataLoader without shuffling.

        Returns:
            DataLoader: Test data loader.
        """
        return self.test_loader