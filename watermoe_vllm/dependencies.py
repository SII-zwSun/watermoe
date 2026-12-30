"""Optional local evaluator, project NLTK resources and deterministic language ID."""
import os
from pathlib import Path
import sys


def enable_vendor():
    vendor = Path(__file__).resolve().parents[1] / "vendor"
    for path in (vendor / "site-packages", vendor):
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
    nltk_data = vendor / "nltk_data"
    if nltk_data.is_dir():
        location = str(nltk_data)
        paths = [entry for entry in os.environ.get("NLTK_DATA", "").split(os.pathsep) if entry and entry != location]
        os.environ["NLTK_DATA"] = os.pathsep.join([location, *paths])
        # Setting the environment alone is insufficient once another metric
        # (e.g. ROUGE stemming) has already imported NLTK.
        nltk = sys.modules.get("nltk")
        data = getattr(nltk, "data", None)
        if data is not None and location not in data.path:
            data.path.insert(0, location)
    try:
        from langdetect import DetectorFactory
    except ImportError:
        return
    # Official language instructions call langdetect.detect. Its default random
    # initialization can change answers across runs on the same response.
    DetectorFactory.seed = 0
