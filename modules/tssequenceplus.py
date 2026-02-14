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

import torch.nn as nn

from tsai.models import TSSequencerPlus
from torch import Tensor


class TSSequencerPlusModule(nn.Module):

    def __init__(self, c_in: int, c_out: int, seq_len: int) -> None:
        super().__init__()
        self.model = TSSequencerPlus.TSSequencerPlus(c_in, c_out, seq_len)
        self.softmax = nn.LogSoftmax(1)

    def forward(self, tensors: Tensor) -> Tensor:
        outputs = self.model(tensors)
        outputs = self.softmax(outputs)
        return outputs
