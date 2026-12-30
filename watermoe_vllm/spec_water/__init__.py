"""Optional speculative-watermark plugin. Importing this module needs no CUDA."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    coupling: str
    family: str
    pseudorandom: bool = False


METHODS = {"none": Method("standard", "none")}
for _family in ("gumbel", "gamma"):
    for _coupling in ("mse", "mws"):
        METHODS[f"{_coupling}_{_family}"] = Method(_coupling, _family)
for _family in ("gumbel", "synthid"):
    for _coupling in ("mse", "mws", "2keys", "comb1", "comb2"):
        METHODS[f"mc_{_coupling}_{_family}"] = Method(_coupling, _family)
    METHODS[f"iclr26_{_family}"] = Method("2keys", _family, True)


def resolve(name):
    try:
        return METHODS[name]
    except (KeyError, TypeError):
        raise ValueError(f"Unknown spec_water_algor {name!r}; choose {', '.join(METHODS)}") from None


def engine_options(name, **config):
    """LLM keyword arguments; merge additional_config with other plugins yourself."""
    resolve(name)
    if name == "none":
        return {}
    return {"additional_config": {"spec_water": {"algorithm": name, **config}},
            "async_scheduling": False, "enforce_eager": True}


def register():
    # vLLM calls general plugins separately in the engine and spawned workers.
    from .plugin import install
    install()
