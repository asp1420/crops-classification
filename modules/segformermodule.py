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

import torch
import torch.nn as nn

from enum import Enum
from transformers import SegformerForSemanticSegmentation, BatchFeature
from lightning import LightningModule
from torchmetrics.classification import BinaryJaccardIndex
from torch.optim.lr_scheduler import StepLR
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class SegModelType(Enum):
    MIT_B0 = 'nvidia/mit-b0'
    MIT_B1 = 'nvidia/mit-b1'
    MIT_B2 = 'nvidia/mit-b2'
    MIT_B3 = 'nvidia/mit-b3'
    MIT_B4 = 'nvidia/mit-b4'
    MIT_B5 = 'nvidia/mit-b5'


class SegModule(LightningModule):
    """PyTorch Lightning module for semantic segmentation using SegFormer architecture.

    Fine-tunes pretrained SegFormer models for parcel boundary segmentation tasks.
    Supports multiple model sizes (MIT-B0 to B5) and uses Jaccard Index (IoU) as the
    primary evaluation metric. Handles training, validation, and testing phases with
    loss tracking and metric computation.
    """

    def __init__(
            self,
            learning_rate: float,
            num_classes: int,
            mtype: SegModelType
        ) -> None:
        """Initialize SegModule with pretrained SegFormer architecture.

        Args:
            learning_rate (float): Initial learning rate for AdamW optimizer.
            num_classes (int): Number of output classes (typically 2 for binary segmentation).
            mtype (SegModelType): SegFormer model size (MIT_B0 to MIT_B5).
        """
        super(SegModule, self).__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.num_classes = num_classes
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_model_name_or_path=mtype.value,
            num_labels=self.num_classes
        )
        self.train_losses = list()
        self.val_losses = list()
        self.test_losses = list()
        self.train_jacc = BinaryJaccardIndex()
        self.val_jacc = BinaryJaccardIndex()
        self.test_jacc = BinaryJaccardIndex()
        self.train_jaccs = list()
        self.val_jaccs = list()
        self.test_jaccs = list()

    def forward(self, pixel_values: Tensor=None, labels: Tensor=None) -> tuple[Tensor, Tensor]:
        """Forward pass through SegFormer model.

        Args:
            pixel_values (Tensor, optional): Input image tensor of shape
                (batch_size, channels, height, width).
            labels (Tensor, optional): Ground truth segmentation masks of shape
                (batch_size, height, width).

        Returns:
            tuple: (loss, logits) where loss is computed if labels provided,
                and logits are the raw model outputs.
        """
        output = self.model(pixel_values=pixel_values, labels=labels)
        return output.loss, output.logits

    def configure_optimizers(self) -> tuple[list[Optimizer], list[LRScheduler]]:
        """Configure optimizer and learning rate scheduler.

        Returns:
            tuple: Lists of optimizers and schedulers. Uses AdamW with StepLR
                that reduces learning rate by 0.1 every 15 epochs.
        """
        optimizer = torch.optim.AdamW(params=self.model.parameters(), lr=self.learning_rate)
        scheduler = StepLR(optimizer, step_size=15, gamma=0.1)
        return [optimizer], [scheduler]

    def training_step(self, batch: BatchFeature, batch_idx: int) -> Tensor:
        """Compute loss and Jaccard Index metric for a training batch.

        Args:
            batch (BatchFeature): Batch containing pixel_values and labels.
            batch_idx (int): Index of the current batch.

        Returns:
            Tensor: Loss value for backpropagation.
        """
        pixel_values, labels = batch["pixel_values"], batch["labels"]
        loss, logits = self(pixel_values=pixel_values, labels=labels)
        upsampled_logits = nn.functional.interpolate(
            logits,
            size=labels.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
        outputs = upsampled_logits[:, 0, :, :]
        sigmoid = nn.functional.sigmoid(outputs)
        metric = self.train_jacc(sigmoid, labels)
        self.train_jaccs.append(metric.detach())
        self.train_losses.append(loss.detach())
        self.log_dict({'train_loss': loss.detach()}, prog_bar=True)
        return loss

    def validation_step(self, batch: BatchFeature, batch_idx: int) -> None:
        """Compute loss and Jaccard Index metric for a validation batch.

        Args:
            batch (BatchFeature): Batch containing pixel_values and labels.
            batch_idx (int): Index of the current batch.
        """
        pixel_values, labels = batch["pixel_values"], batch["labels"]
        loss, logits = self(pixel_values=pixel_values, labels=labels)
        upsampled_logits = nn.functional.interpolate(
            logits,
            size=labels.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
        outputs = upsampled_logits[:, 0, :, :]
        sigmoid = nn.functional.sigmoid(outputs)
        metric = self.val_jacc(sigmoid, labels)
        self.val_jaccs.append(metric.detach())
        self.val_losses.append(loss.detach())
        self.log_dict({'val_loss': loss.detach()})

    def test_step(self, batch: BatchFeature, batch_idx: int) -> None:
        """Compute loss and Jaccard Index metric for a test batch.

        Args:
            batch (BatchFeature): Batch containing pixel_values and labels.
            batch_idx (int): Index of the current batch.
        """
        pixel_values, labels = batch["pixel_values"], batch["labels"]
        loss, logits = self(pixel_values=pixel_values, labels=labels)
        upsampled_logits = nn.functional.interpolate(
            logits,
            size=labels.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
        outputs = upsampled_logits[:, 0, :, :]
        sigmoid = nn.functional.sigmoid(outputs)
        metric = self.test_jacc(sigmoid, labels)
        self.test_jaccs.append(metric.detach())
        self.test_losses.append(loss.detach())
        self.log_dict({'test_loss': loss.detach()})

    def on_train_epoch_end(self) -> None:
        """Compute and log aggregated training metrics at epoch end."""
        mean_loss = torch.stack(self.train_losses).mean()
        mean_jacc = torch.stack(self.train_jaccs).mean()
        self.log_dict({
            'train_loss_epoch': mean_loss,
            'train_jaccard_epoch': mean_jacc,
        })
        self.train_losses.clear()
        self.train_jaccs.clear()

    def on_validation_epoch_end(self) -> None:
        """Compute and log aggregated validation metrics at epoch end."""
        mean_loss = torch.stack(self.val_losses).mean()
        mean_jacc = torch.stack(self.val_jaccs).mean()
        self.log_dict({
            'val_loss_epoch': mean_loss,
            'val_jaccard_epoch': mean_jacc,
        })
        self.val_losses.clear()
        self.val_jaccs.clear()

    def on_test_epoch_end(self) -> None:
        """Compute and log aggregated test metrics at epoch end."""
        mean_loss = torch.stack(self.test_losses).mean()
        mean_jacc = torch.stack(self.test_jaccs).mean()
        self.log_dict({
            'test_loss_epoch': mean_loss,
            'test_jaccard_epoch': mean_jacc,
        })
        self.test_losses.clear()
        self.test_jaccs.clear()
