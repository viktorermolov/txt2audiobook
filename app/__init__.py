"""Local audiobook generator: Russian text → M4B, Telegram-driven, Pi-friendly."""

import os

# ONNX Runtime 1DS initializes before its Python opt-out API can take
# effect. Disable the uploader for the process lifetime before any import.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

__version__ = "0.2.1"
