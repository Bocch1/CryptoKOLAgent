"""Language selected when the application process starts."""
import os
from typing import Literal


def app_language() -> Literal["zh-CN", "en"]:
    return "en" if os.environ.get("CKA_LANGUAGE", "zh-CN").strip().lower() == "en" else "zh-CN"


def explanation_language_instruction() -> str:
    language = "English" if app_language() == "en" else "Simplified Chinese"
    return f"Write all user-facing explanatory prose in {language}. Preserve schema fields, enum values, and IDs exactly."
