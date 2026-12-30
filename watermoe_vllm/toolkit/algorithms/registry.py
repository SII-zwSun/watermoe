"""Lazy watermark discovery; listing algorithms does not load ML dependencies."""
from importlib import import_module


_ENTRIES = {
    "spec_water": ("spec_water", "SpecWaterWatermark", "speculative", False),
    "kgw": ("kgw", "KGWWatermark", "token", False),
    "exp_gumbel": ("exp_gumbel", "EXPGumbelWatermark", "token", False),
    "ewd": ("ewd", "EWDWatermark", "token", True),
    "synthid": ("synthid", "SynthIDWatermark", "token", False),
    "morphmark": ("morphmark", "MorphMarkWatermark", "token", False),
    "semstamp": ("semstamp", "SemStampWatermark", "semantic", False),
    "pmark": ("pmark", "PMarkWatermark", "semantic", True),
    "reasonmark": ("reasonmark", "ReasonMarkWatermark", "token", False),
    "watermoe": ("watermoe", "WaterMoEWatermark", "routing", True),
    "watermark_tradeoff": ("watermark_tradeoff", "WatermarkTradeoffWatermark", "speculative", False),
}
_ALIASES = {"expgumbel": "exp_gumbel", "expgumbl": "exp_gumbel",
            "exp_gumbl": "exp_gumbel", "synth_id": "synthid", "morph_mark": "morphmark",
            "sem_stamp": "semstamp", "p_mark": "pmark", "reason_mark": "reasonmark",
            "water_moe": "watermoe", "tradeoff": "watermark_tradeoff"}


def canonical_name(name):
    key = str(name).strip().lower().replace("-", "_")
    key = _ALIASES.get(key, key)
    if key not in _ENTRIES:
        raise ValueError(f"Unknown watermark {name!r}; choose from {', '.join(_ENTRIES)}")
    return key


def create_watermark(name, config=None, **kwargs):
    key = canonical_name(name)
    module, cls, _, _ = _ENTRIES[key]
    return getattr(import_module(f"{__package__}.{module}"), cls)(config or {}, **kwargs)


def list_algorithms():
    return [{"name": name, "kind": entry[2], "requires_model_for_detection": entry[3],
             "module": f"{__package__}.{entry[0]}"} for name, entry in _ENTRIES.items()]
