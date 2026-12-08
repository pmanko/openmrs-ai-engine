"""Module alias delegating to ``med_agent_core.ranked_candidates``."""

import sys

import med_agent_core.ranked_candidates as _impl

sys.modules[__name__] = _impl
