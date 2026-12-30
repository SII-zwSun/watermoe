"""Independent clean-set calibration entry point for MorphMark."""
from .base import BaseCalibrator


class MorphMarkCalibrator(BaseCalibrator):
    algorithm_name = 'morphmark'


def calibrate(rows, target_fpr=0.01, **kwargs):
    return MorphMarkCalibrator().fit(rows, target_fpr, **kwargs)
