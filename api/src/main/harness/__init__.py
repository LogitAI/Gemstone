"""
Gemstone's own harness: what its chat puts between the user and the model (SPEC S1.6).

Serving is below it: the engine, the registry, the model store and the public routes import nothing from
here, so that they serve another harness, or another program, as they serve this one. The chat's WebSocket
(`server.py`) and the in-app chat (`inapp.py`) go through it. An outside harness, such as OpenCode or
Claude Code, comes through a public route and keeps its own sequence.
"""
from .history import ChatHistory, time_prefix
from .loop import Harness
from .profiles import Profile, profile_for

__all__ = ["ChatHistory", "Harness", "Profile", "profile_for", "time_prefix"]
