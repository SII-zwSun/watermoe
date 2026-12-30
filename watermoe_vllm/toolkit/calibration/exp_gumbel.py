"""Independent clean-set calibration entry point for EXPGumbel."""
from .base import BaseCalibrator


class EXPGumbelCalibrator(BaseCalibrator):
    algorithm_name = 'exp_gumbel'


def calibrate(rows, target_fpr=0.01, **kwargs):
    return EXPGumbelCalibrator().fit(rows, target_fpr, **kwargs)
