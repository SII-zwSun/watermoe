"""Independent clean-set calibration entry point for ReasonMark."""
from .base import BaseCalibrator


class ReasonMarkCalibrator(BaseCalibrator):
    algorithm_name = 'reasonmark'


def calibrate(rows, target_fpr=0.01, **kwargs):
    return ReasonMarkCalibrator().fit(rows, target_fpr, **kwargs)
