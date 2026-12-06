"""Compatibility entry point for the installable research app."""
from cryptokolagent.interfaces.research_web.app import create_app

__all__ = ["create_app"]
