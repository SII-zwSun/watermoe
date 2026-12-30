"""Independent clean-set calibration entry point for PMark."""
from .base import BaseCalibrator


class PMarkCalibrator(BaseCalibrator):
    algorithm_name = 'pmark'


def calibrate(rows, target_fpr=0.01, **kwargs):
    return PMarkCalibrator().fit(rows, target_fpr, **kwargs)
