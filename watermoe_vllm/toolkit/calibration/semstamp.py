"""Independent clean-set calibration entry point for SemStamp."""
from .base import BaseCalibrator


class SemStampCalibrator(BaseCalibrator):
    algorithm_name = 'semstamp'


def calibrate(rows, target_fpr=0.01, **kwargs):
    return SemStampCalibrator().fit(rows, target_fpr, **kwargs)
