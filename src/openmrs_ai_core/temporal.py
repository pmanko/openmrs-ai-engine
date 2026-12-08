"""Module alias delegating to ``med_agent_core.temporal``."""

import sys

import med_agent_core.temporal as _impl

sys.modules[__name__] = _impl
