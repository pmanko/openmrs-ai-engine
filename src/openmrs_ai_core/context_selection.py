"""Module alias delegating to ``med_agent_core.context_selection``."""

import sys

import med_agent_core.context_selection as _impl

sys.modules[__name__] = _impl
