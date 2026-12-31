"""Compatibility import for the native LAP implementation."""

import sys

from . import lap

# The old and new paths share the same module state.
sys.modules[__name__] = lap
