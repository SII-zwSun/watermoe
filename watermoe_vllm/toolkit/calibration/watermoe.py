"""Independent clean-set calibration entry point for WaterMoE."""
from .base import BaseCalibrator


class WaterMoECalibrator(BaseCalibrator):
    algorithm_name = 'watermoe'


def calibrate(rows, target_fpr=0.01, **kwargs):
    return WaterMoECalibrator().fit(rows, target_fpr, **kwargs)
