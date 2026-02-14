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

import albumentations as aug

from albumentations import Compose
from torch import Tensor


def mrcnn_train_transform() -> Compose:
    transforms = [
        aug.RandomRotate90(),
        aug.HorizontalFlip(),
        aug.VerticalFlip(),
    ]
    transform = aug.Compose(
        transforms=aug.OneOf(transforms=transforms),
        bbox_params=aug.BboxParams(format='pascal_voc', label_fields=['labels'])
    )
    return transform


def mrcnn_valid_transform() -> Compose:
    transform = aug.Compose(
        transforms=list(),
        bbox_params=aug.BboxParams(format='pascal_voc', label_fields=['labels'])
    )
    return transform


def segformer_train_transform(size: int) -> Compose:
    transforms = [
        aug.Resize(width=size, height=size),
        aug.OneOf([
            aug.HorizontalFlip(p=1.0),
            aug.VerticalFlip(p=1.0),
            aug.RandomRotate90(p=1.0),
        ], p=0.25),
        aug.GaussianBlur(blur_limit=(3, 5), p=0.15),
    ]
    transform = aug.Compose(transforms=transforms)
    return transform


def segformer_valid_transform(size: int) -> Compose:
    transform = aug.Compose(
        transforms=[
            aug.Resize(width=size, height=size)
        ]
    )
    return transform


def to_tensor(x: Tensor, **kwargs) -> Tensor:
    return x.transpose(2, 0, 1).astype('float32')


def get_preprocessing(preprocessing_fn) -> Compose:
    transform = [
        aug.Lambda(image=preprocessing_fn),
        aug.Lambda(image=to_tensor, mask=to_tensor),
    ]
    return aug.Compose(transform)
