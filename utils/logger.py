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

import logging

logger = logging.getLogger('crops')
logger.setLevel(logging.INFO)

log_format = '%(asctime)s (%(name)s) %(levelname)s: %(message)s'
logging.basicConfig(format=log_format)


class Logger:
    """Logging utility for the crops classification system.

    Provides static methods for logging informational, warning, and error messages.
    """

    @staticmethod
    def info(message: str) -> None:
        """Log an informational message.

        Args:
            message (str): Message to log.
        """
        logger.info(message)

    @staticmethod
    def warning(message: str) -> None:
        """Log a warning message.

        Args:
            message (str): Message to log.
        """
        logger.warning(message)

    @staticmethod
    def error(message: str) -> None:
        """Log an error message.

        Args:
            message (str): Message to log.
        """
        logger.error(message)
