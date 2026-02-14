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

from modules import (
    InceptionTimeModule,
    TSTModule,
    TSSequencerPlusModule
)
from modules import TSModuleType
from utils.logger import Logger

type TSModule = InceptionTimeModule | TSTModule | TSSequencerPlusModule

class FactoryTSModule:
    """Factory for creating time-series classification models.

    Provides a factory method to instantiate various time-series architectures
    (InceptionTime, TST, TSSequencerPlus) based on configuration.
    """

    @staticmethod
    def create(mtype: TSModuleType, c_in: int, c_out: int, seq_len: int) -> TSModule:
        """Create a time-series classification model.

        Args:
            mtype (TSModuleType): Type of time-series model to create
                (INCEPTIONTIME, TST, or TSSEQUENCEPLUS).
            c_in (int): Number of input channels (spectral features).
            c_out (int): Number of output classes.
            seq_len (int): Length of input time-series sequences.

        Returns:
            TSModule: Instantiated time-series model.

        Raises:
            AssertionError: If mtype is not recognized.
        """
        model = None
        if mtype == TSModuleType.INCEPTIONTIME:
            model = InceptionTimeModule(c_in=c_in, c_out=c_out, seq_len=seq_len)
        elif mtype == TSModuleType.TST:
            model = TSTModule(c_in=c_in, c_out=c_out, seq_len=seq_len)
        elif mtype == TSModuleType.TSSEQUENCEPLUS:
            model = TSSequencerPlusModule(c_in=c_in, c_out=c_out, seq_len=seq_len)
        assert model is not None, Logger.info('🔴 Incorrect model type!')
        Logger.info(f'🤖 Created module {mtype.name}')
        return model
