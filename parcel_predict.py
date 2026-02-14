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

from jsonargparse import CLI
from dataclasses import dataclass

from predictors.basepredictor import SegModelType
from predictors.factory import ParcelPredictorFactory


@dataclass
class ParcelPredictor:
    """
    Predict parcel data from image tiles using a specified model.
    """

    def predict(
            self,
            tiles_path: str,
            image_height: int,
            image_width: int,
            model_name: str,
            model_type: SegModelType,
            output_path: str,
            score_threshold: float = 0.75
        ) -> None:
        """
        Predict parcel data from image tiles.

        Args:
            tiles_path (str): The path to the directory containing image tiles.
            image_height (int): The height of the images in pixels.
            image_width (int): The width of the images in pixels.
            model_name (str): The name of the model to be used for prediction.
            model_type (SegModelType): The type of segmentation model to use.
            output_path (str): The path where the output predictions will be saved.
            score_threshold (float, optional): The threshold for prediction scores. 
                                                Defaults to 0.75.
        """
        params = {"tiles_path": tiles_path, "image_height": image_height,
            "image_width": image_width, "model_name": model_name,
            "output_path": output_path, "score_threshold": score_threshold,
        }
        predictor = ParcelPredictorFactory.create(mtype=model_type, **params)
        predictor.predict_tiles()


if __name__ == "__main__":
    CLI(ParcelPredictor)
