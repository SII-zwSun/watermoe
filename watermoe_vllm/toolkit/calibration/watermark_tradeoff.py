"""Independent clean-set calibration entry point for WatermarkTradeoff."""
from .base import BaseCalibrator


class WatermarkTradeoffCalibrator(BaseCalibrator):
    algorithm_name = 'watermark_tradeoff'


def calibrate(rows, target_fpr=0.01, **kwargs):
    return WatermarkTradeoffCalibrator().fit(rows, target_fpr, **kwargs)
