"""Compatibility alias for the original lab entry point."""

import sys
from visual_inspection import queue

sys.modules[__name__] = queue
