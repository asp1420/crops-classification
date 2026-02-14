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
import torch

from modules.tsfactory import FactoryTSModule
from modules import TSModuleType
from torch.utils.data import DataLoader
from torch.nn.functional import cross_entropy
from datasets.cropdatasettrain import CropTrainDataset
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torchmetrics import Accuracy
from lightning import LightningModule
from torch import Tensor
from torch.optim import Optimizer
from typing import Any


#type Channels = list[str]
#type ConfigOptimizer = tuple[list[Optimizer], list[StepLR]]
#type Batch = tuple[Tensor, Tensor]
#type Step = dict[str, Any]


class CropModule(LightningModule):
    """PyTorch Lightning module for crop time-series classification.

    Integrates a time-series neural network model for multi-class crop classification.
    Handles training loop, validation, loss computation with class weights, and metric
    tracking. Supports various time-series architectures via factory pattern.
    """

    def __init__(
            self,
            mtype: TSModuleType,
            seq_len: int,
            num_channels: int,
            num_classes: int,
            learning_rate: float,
            path: str,
            batch_size: int,
            num_workers: int,
            channel_list
        ) -> None:
        """Initialize CropModule with model architecture and training configuration.

        Args:
            mtype (TSModuleType): Time-series module type (e.g., 'inception', 'transformer').
            seq_len (int): Length of temporal sequences in input data.
            num_channels (int): Number of input channels (spectral bands).
            num_classes (int): Number of crop classes for classification.
            learning_rate (float): Initial learning rate for optimizer.
            path (str): Base directory path containing train/validation CSV files.
            batch_size (int): Batch size for DataLoader.
            num_workers (int): Number of workers for parallel data loading.
            channel_list: List of channel names to extract from data.
        """
        super(CropModule, self).__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.path = path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.channels = num_channels
        self.channel_list = channel_list
        self.model = FactoryTSModule.create(
            mtype=mtype,
            c_in=num_channels,
            c_out=num_classes,
            seq_len=seq_len
        )
        self.train_acc = Accuracy(task='multiclass', num_classes=num_classes)
        self.val_acc = Accuracy(task='multiclass', num_classes=num_classes)
        self.train_loss = list()
        self.val_loss = list()

    def forward(self, tensors: Tensor) -> Tensor:
        """Forward pass through the time-series model.

        Args:
            tensors (Tensor): Input tensor of shape (batch_size, num_channels, seq_len).

        Returns:
            Tensor: Log-probabilities of shape (batch_size, num_classes).
        """
        outputs = self.model(tensors)
        return outputs

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler for training.

        Returns:
            tuple: Lists of optimizers and schedulers. Uses Adam optimizer with
                StepLR scheduler that reduces learning rate by 0.1 every 20 epochs.
        """
        optimizer = Adam(self.parameters(), lr=self.learning_rate)
        scheduler = StepLR(optimizer, step_size=20, gamma=0.1)
        return [optimizer], [scheduler]

    def training_step(self, batch, batch_idx: int):
        """Compute loss and metrics for a single training batch.

        Args:
            batch (tuple): Batch containing input series and target labels.
            batch_idx (int): Index of the current batch.

        Returns:
            dict: Dictionary with loss and accuracy metrics for logging.
        """
        series, targets = batch
        output = self(series)
        loss = cross_entropy(output, targets, self.train_class_weights)
        acc = self.train_acc(torch.exp(output), targets)
        metrics = {'loss': loss, 'train_loss': loss.detach(), 'train_acc': acc}
        self.log_dict(metrics, prog_bar=True)
        self.train_loss.append(loss.detach())
        return metrics

    def validation_step(self, batch, batch_idx: int) -> None:
        """Compute loss and metrics for a single validation batch.

        Args:
            batch (tuple): Batch containing input series and target labels.
            batch_idx (int): Index of the current batch.
        """
        series, targets = batch
        output = self(series)
        loss = cross_entropy(output, targets, self.val_class_weights)
        acc = self.val_acc(torch.exp(output), targets)
        metrics = {'loss': loss, 'val_loss': loss.detach(), 'val_acc': acc}
        self.log_dict(metrics)
        self.val_loss.append(loss.detach())

    def on_train_epoch_end(self) -> None:
        """Compute and log aggregated training metrics at epoch end."""
        mean_loss = torch.stack(self.train_loss).mean()
        mean_acc = self.train_acc.compute()
        metrics = {'train_loss_epoch': mean_loss, 'train_acc_epoch': mean_acc}
        self.log_dict(metrics, prog_bar=True)
        self.train_loss.clear()

    def on_validation_epoch_end(self) -> None:
        """Compute and log aggregated validation metrics at epoch end."""
        mean_loss = torch.stack(self.val_loss).mean()
        mean_acc = self.val_acc.compute()
        metrics = {'val_loss_epoch': mean_loss, 'val_acc_epoch': mean_acc}
        self.log_dict(metrics)
        self.val_loss.clear()

    def setup(self, stage: str) -> None:
        """Prepare training and validation datasets and dataloaders.

        Creates CropTrainDataset instances from CSV files, computes class weights
        for imbalanced data handling, and initializes DataLoaders for training
        and validation phases.

        Args:
            stage (str): Training stage identifier (used by Lightning framework).
        """
        train_dataset = CropTrainDataset(
            filename=os.path.join(self.path, 'train.csv'),
            channels=self.channel_list
        )
        self.train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=True
        )
        val_dataset = CropTrainDataset(
            filename=os.path.join(self.path, 'validation.csv'),
            channels=self.channel_list
        )
        self.val_loader = DataLoader(
            dataset=val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True
        )
        self.train_class_weights = torch.tensor(self.train_loader.dataset.get_class_weight()).float().cuda()
        self.val_class_weights = torch.tensor(self.val_loader.dataset.get_class_weight()).float().cuda()

    def train_dataloader(self) -> DataLoader:
        """Return the training DataLoader.

        Returns:
            DataLoader: Training data loader with shuffling enabled.
        """
        return self.train_loader

    def val_dataloader(self) -> DataLoader:
        """Return the validation DataLoader.

        Returns:
            DataLoader: Validation data loader without shuffling.
        """
        return self.val_loader
