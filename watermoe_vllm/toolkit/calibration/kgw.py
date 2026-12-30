"""Independent clean-set calibration entry point for KGW."""
from .base import BaseCalibrator


class KGWCalibrator(BaseCalibrator):
    algorithm_name = 'kgw'


def calibrate(rows, target_fpr=0.01, **kwargs):
    return KGWCalibrator().fit(rows, target_fpr, **kwargs)
