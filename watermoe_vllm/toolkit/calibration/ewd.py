"""Independent clean-set calibration entry point for EWD."""
from .base import BaseCalibrator


class EWDCalibrator(BaseCalibrator):
    algorithm_name = 'ewd'


def calibrate(rows, target_fpr=0.01, **kwargs):
    return EWDCalibrator().fit(rows, target_fpr, **kwargs)
