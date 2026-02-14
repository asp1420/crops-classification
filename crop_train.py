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

from lightning.pytorch.cli import LightningCLI
from modules.cropmodule import CropModule


def main() -> None:
    """Main entry point for training crop classification models using PyTorch Lightning.

    Initializes a LightningCLI interface that allows training of CropModule models
    with configuration files. Supports command-line overrides of hyperparameters
    and automatically saves the training configuration.
    """
    LightningCLI(model_class=CropModule,
                 save_config_kwargs={"overwrite": True})


if __name__ == '__main__':
    main()
