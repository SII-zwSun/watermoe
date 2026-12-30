"""Compatibility entry point for the unified toolkit CLI."""
import sys

from .toolkit.cli import main as toolkit_main


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["toolkit"]:
        args = args[1:]
    return toolkit_main(args)
