"""Per-algorithm calibration with reusable leakage-checked frozen thresholds."""
from .base import BaseCalibrator, CalibrationArtifact, evaluate_scores, fingerprint, fit_calibration
from .kgw import KGWCalibrator
from .exp_gumbel import EXPGumbelCalibrator
from .ewd import EWDCalibrator
from .synthid import SynthIDCalibrator
from .morphmark import MorphMarkCalibrator
from .semstamp import SemStampCalibrator
from .pmark import PMarkCalibrator
from .reasonmark import ReasonMarkCalibrator
from .watermoe import WaterMoECalibrator
from .watermark_tradeoff import WatermarkTradeoffCalibrator
from .spec_water import SpecWaterCalibrator

CALIBRATORS = {
    'spec_water': SpecWaterCalibrator,
    'kgw': KGWCalibrator,
    'exp_gumbel': EXPGumbelCalibrator,
    'ewd': EWDCalibrator,
    'synthid': SynthIDCalibrator,
    'morphmark': MorphMarkCalibrator,
    'semstamp': SemStampCalibrator,
    'pmark': PMarkCalibrator,
    'reasonmark': ReasonMarkCalibrator,
    'watermoe': WaterMoECalibrator,
    'watermark_tradeoff': WatermarkTradeoffCalibrator
}


def get_calibrator(name):
    """Return an algorithm-specific calibrator; thresholds never use test labels."""
    return CALIBRATORS[name]()
