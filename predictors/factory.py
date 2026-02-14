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

from predictors.mrcnnpredictor import MRCNNPredictor
from predictors.segformerpredictor import SegFormerPredictor
from predictors.basepredictor import SegModelType, BasePredictor


class ParcelPredictorFactory:
    """Factory for creating parcel boundary segmentation predictors.

    Provides a factory method to instantiate segmentation model predictors
    (Mask R-CNN or SegFormer) based on configuration type.
    """

    @staticmethod
    def create(mtype: SegModelType, *args, **kwargs) -> BasePredictor:
        """Create a segmentation predictor instance.

        Args:
            mtype (SegModelType): Type of segmentation model (MRCNN or SEGFORMER).
            *args: Positional arguments (currently unused).
            **kwargs: Keyword arguments passed to predictor constructor
                (tiles_path, image_height, image_width, model_name, output_path, score_threshold).

        Returns:
            BasePredictor: Instance of MRCNNPredictor or SegFormerPredictor.
        """
        model = None
        match mtype:
            case SegModelType.MRCNN:
                model = MRCNNPredictor(**kwargs)
            case SegModelType.SEGFORMER:
                model = SegFormerPredictor(**kwargs)
        return model
