"""Module alias delegating to ``med_agent_core.table_blocks``."""

import sys

import med_agent_core.table_blocks as _impl

sys.modules[__name__] = _impl
