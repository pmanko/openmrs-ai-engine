"""Module alias delegating to ``med_agent_core.chart_serializer``."""

import sys

import med_agent_core.chart_serializer as _impl

sys.modules[__name__] = _impl
