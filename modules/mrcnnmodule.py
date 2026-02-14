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
import torch.nn as nn
from torchmetrics.classification import BinaryJaccardIndex

from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from lightning import LightningModule
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from evaluations.coco_eval import CocoEvaluator
from torch.utils.data import DataLoader
from evaluations.utils import collate_fn
from evaluations.coco_utils import get_coco_api_from_dataset
from datasets.mrcnndataset import MRCNNDataset
from augmentation.segaugmentation import (
    mrcnn_train_transform,
    mrcnn_valid_transform
)
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torch.optim import Optimizer
from utils.masks import format_tensors_for_metrics
from torch import Tensor
from typing import Any

type ConfigOptimizer = tuple[list[Optimizer], list[StepLR]]
type Step = dict[str, Any]


class MRCNNModule(LightningModule):
    """PyTorch Lightning module for Mask R-CNN instance segmentation.

    Fine-tunes Mask R-CNN ResNet-50 FPN architecture for parcel boundary
    detection and segmentation. Supports multi-channel imagery, handles class
    adaptation, and evaluates using COCO metrics and Jaccard Index.
    """
    IOU_TYPES = ['segm']
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def __init__(
            self,
            num_classes: int,
            num_channels: int,
            learning_rate: float,
            data_path: str,
            batch_size: int,
            workers: int
        ) -> None:
        """Initialize MRCNNModule with Mask R-CNN architecture and training configuration.

        Args:
            num_classes (int): Number of object classes (including background).
            num_channels (int): Number of input image channels (typically 3 or 4 for RGB or RGBN).
            learning_rate (float): Initial learning rate for Adam optimizer.
            data_path (str): Base directory path containing train/validation/test subdirectories.
            batch_size (int): Batch size for DataLoaders.
            workers (int): Number of workers for parallel data loading.
        """
        super(MRCNNModule, self).__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        self.num_channels = num_channels
        self.learning_rate = learning_rate
        self.data_path = data_path
        self.batch_size = batch_size
        self.workers = workers
        self.model = maskrcnn_resnet50_fpn_v2(weights='DEFAULT')
        self.model.roi_heads.box_predictor = FastRCNNPredictor(
            self.model.roi_heads.box_predictor.cls_score.in_features,
            self.num_classes
        )
        hidden_layer = 256
        self.model.roi_heads.mask_predictor = MaskRCNNPredictor(
            self.model.roi_heads.mask_predictor.conv5_mask.in_channels,
            hidden_layer,
            self.num_classes
        )
        self.add_channels()
        self.val_coco_evaluator = None
        self.val_coco_dataset = None
        self.test_coco_evaluator = None
        self.test_coco_dataset = None
        self.train_step_losses = list()
        self.train_step_mask_losses = list()
        self.val_jacc = BinaryJaccardIndex()
        self.test_jacc = BinaryJaccardIndex()
        self.val_jaccs = list()
        self.test_jaccs = list()

    def add_channels(self) -> None:
        """Adapt first convolutional layer to accept multi-channel input.

        Modifies the backbone's first convolutional layer from 3 channels to
        the specified number of channels. Extra channels are initialized by
        replicating the first channel's weights.
        """
        image_mean = [0.485, 0.456, 0.406]
        image_std = [0.229, 0.224, 0.225]
        for _ in range(self.num_channels-3):
            image_mean.append(image_mean[0])
            image_std.append(image_std[0])
        conv1_w = self.model.backbone.body.conv1.weight.clone()
        conv1_w_idx0 = self.model.backbone.body.conv1.weight[:, 0].clone()
        self.model.transform = GeneralizedRCNNTransform(
            min_size=800, max_size=1333, image_mean=image_mean, image_std=image_std
        )
        self.model.backbone.body.conv1 = nn.Conv2d(
            in_channels=self.num_channels, out_channels=64, kernel_size=7, stride=2,
            padding=3, bias=False
        )
        with torch.no_grad():
            self.model.backbone.body.conv1.weight[:, :3].weight = conv1_w
            for idx in range(3, self.num_channels):
                self.model.backbone.body.conv1.weight[:, idx].weight = conv1_w_idx0

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through Mask R-CNN model.

        Args:
            x (Tensor): Input tensor or list of tensors.

        Returns:
            Tensor: Model outputs (loss during training, predictions during inference).
        """
        return self.model(x)

    def configure_optimizers(self) -> ConfigOptimizer:
        """Configure optimizer and learning rate scheduler.

        Returns:
            tuple: Lists of optimizers and schedulers. Uses Adam with StepLR
                that reduces learning rate by 0.1 every 20 epochs.
        """
        optimizer = Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = StepLR(optimizer, step_size=20, gamma=0.1)
        return [optimizer], [scheduler]

    def training_step(self, batch: Tensor, *batch_idx: int) -> Step:
        """Compute loss for a training batch.

        Args:
            batch (Tensor): Batch containing images and target annotations.
            *batch_idx (int): Batch index (variadic argument from Lightning).

        Returns:
            dict: Dictionary with total loss and mask loss values.
        """
        images, targets = batch
        images = [image for image in images]
        targets = [{k: v for k, v in t.items()} for t in targets]
        outputs = self.model(images, targets)
        loss = sum(loss for loss in outputs.values())
        loss_mask = outputs['loss_mask']
        self.log_dict({'loss_mask': loss_mask})
        self.train_step_losses.append(loss.detach())
        self.train_step_mask_losses.append(loss_mask.detach())
        return {'loss': loss, 'loss_mask': loss_mask.detach()}

    def on_train_epoch_end(self) -> None:
        """Compute and log aggregated training metrics at epoch end."""
        mean_loss = torch.stack(self.train_step_losses).mean()
        mean_loss_mask = torch.stack(self.train_step_mask_losses).mean()
        mean_losses = {'mean_loss': mean_loss, 'mean_loss_mask': mean_loss_mask}
        self.log_dict(mean_losses)
        self.train_step_losses.clear()
        self.train_step_mask_losses.clear()

    def validation_step(self, batch: Tensor, *batch_idx: int) -> None:
        """Compute predictions and metrics for a validation batch.

        Args:
            batch (Tensor): Batch containing images and target annotations.
            *batch_idx (int): Batch index (variadic argument from Lightning).
        """
        images, targets = batch
        images = [image for image in images]
        outputs = self.model(images)
        foutputs, ftargets = format_tensors_for_metrics(
            outputs=outputs,
            targets=targets,
            device=self.DEVICE
        )
        jaccard = self.val_jacc(foutputs, ftargets)
        self.val_jaccs.append(jaccard.detach())
        outputs = [{k: v.to('cpu') for k, v in t.items()} for t in outputs]
        res = {target['image_id'].item(): output for target, output in zip(targets, outputs)}
        self.val_coco_evaluator.update(res)

    def on_validation_epoch_end(self) -> None:
        """Compute and log COCO metrics and Jaccard Index at validation epoch end."""
        self.val_coco_evaluator.synchronize_between_processes()
        self.val_coco_evaluator.accumulate()
        self.val_coco_evaluator.summarize()
        segm_prec_iou = self.val_coco_evaluator.coco_eval['segm'].stats[0]
        self.val_coco_evaluator = CocoEvaluator(self.val_coco_dataset, self.IOU_TYPES)
        mean_jacc = torch.stack(self.val_jaccs).mean()
        metrics = {
            'val_prec_iou': segm_prec_iou,
            'val_jaccard_epoch': mean_jacc
        }
        self.log_dict(metrics)
        self.val_jaccs.clear()

    def test_step(self, batch: Tensor, *batch_idx: int) -> None:
        """Compute predictions and metrics for a test batch.

        Args:
            batch (Tensor): Batch containing images and target annotations.
            *batch_idx (int): Batch index (variadic argument from Lightning).
        """
        images, targets = batch
        images = [image for image in images]
        outputs = self.model(images)
        foutputs, ftargets = format_tensors_for_metrics(
            outputs=outputs,
            targets=targets,
            device=self.DEVICE
        )
        jaccard = self.test_jacc(foutputs, ftargets)
        self.test_jaccs.append(jaccard.detach())
        outputs = [{k: v.to('cpu') for k, v in t.items()} for t in outputs]
        res = {target['image_id'].item(): output for target, output in zip(targets, outputs)}
        self.test_coco_evaluator.update(res)

    def on_test_epoch_end(self) -> None:
        """Compute and log COCO metrics and Jaccard Index at test epoch end."""
        self.test_coco_evaluator.synchronize_between_processes()
        self.test_coco_evaluator.accumulate()
        self.test_coco_evaluator.summarize()
        segm_prec_iou = self.test_coco_evaluator.coco_eval['segm'].stats[0]
        self.test_coco_evaluator = CocoEvaluator(self.val_coco_dataset, self.IOU_TYPES)
        mean_jacc = torch.stack(self.test_jaccs).mean()
        metrics = {
            'test_prec_iou': segm_prec_iou,
            'test_jaccard_epoch': mean_jacc
        }
        self.log_dict(metrics)
        self.test_jaccs.clear()

    def setup(self, stage: str) -> None:
        """Prepare training, validation, and test datasets and dataloaders.

        Creates MRCNNDataset instances with appropriate augmentations and
        initializes DataLoaders. Sets up COCO evaluators for validation and testing.

        Args:
            stage (str): Training stage identifier (used by Lightning framework).
        """
        val_dataset = MRCNNDataset(
            root=os.path.join(self.data_path, 'validation'),
            num_channels=self.num_channels,
            transforms=mrcnn_valid_transform()
        )
        self.val_loader = DataLoader(
            dataset=val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.workers,
            collate_fn=collate_fn
        )
        self.val_coco_dataset = get_coco_api_from_dataset(self.val_loader.dataset)
        self.val_coco_evaluator = CocoEvaluator(self.val_coco_dataset, self.IOU_TYPES)
        test_dataset = MRCNNDataset(
            root=os.path.join(self.data_path, 'test'),
            num_channels=self.num_channels,
            transforms=mrcnn_valid_transform()
        )
        self.test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.workers,
            collate_fn=collate_fn
        )
        self.test_coco_dataset = get_coco_api_from_dataset(self.test_loader.dataset)
        self.test_coco_evaluator = CocoEvaluator(self.test_coco_dataset, self.IOU_TYPES)
        train_dataset = MRCNNDataset(
            root=os.path.join(self.data_path, 'train'),
            num_channels=self.num_channels,
            transforms=mrcnn_train_transform()
        )
        self.train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=self.batch_size,
            shuffle=True, num_workers=self.workers,
            collate_fn=collate_fn
        )

    def train_dataloader(self) -> DataLoader:
        """Return the training DataLoader.

        Returns:
            DataLoader: Training data loader with shuffling and augmentations.
        """
        return self.train_loader

    def val_dataloader(self) -> DataLoader:
        """Return the validation DataLoader.

        Returns:
            DataLoader: Validation data loader without shuffling.
        """
        return self.val_loader

    def test_dataloader(self) -> DataLoader:
        """Return the test DataLoader.

        Returns:
            DataLoader: Test data loader without shuffling.
        """
        return self.test_loader
