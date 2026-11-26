import importlib
import os


def load(default: str):
    """Import the module under test. Set IMPL=<module> (e.g. IMPL=rewrite_1) to score a from-memory rewrite."""
    return importlib.import_module(os.environ.get("IMPL") or default)
