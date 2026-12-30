"""Independent clean-set calibration entry point for SynthID."""
from .base import BaseCalibrator


class SynthIDCalibrator(BaseCalibrator):
    algorithm_name = 'synthid'


def calibrate(rows, target_fpr=0.01, **kwargs):
    return SynthIDCalibrator().fit(rows, target_fpr, **kwargs)
