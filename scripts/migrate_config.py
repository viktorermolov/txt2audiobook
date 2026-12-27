"""Create a new TinyVanya config beside a legacy Silero config (no in-place edit)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from app.config import AppConfig


def migrate_config(raw: dict, speaker: str = "M1") -> dict:
    """Preserve non-TTS settings and existing pace/pause/thread choices."""
    if not isinstance(raw, dict):
        raise ValueError("Invalid config")
    original = raw.get("tts", {})
    if not isinstance(original, dict) or original.get("model", "v5_5_ru") != "v5_5_ru":
        raise ValueError("Expected a legacy Silero v5_5_ru configuration")
    result = dict(raw)
    result["tts"] = {
        "model": "tiny-vanya-0.4.14",
        "speaker": speaker,
        "sample_rate": 24000,
        "speed": 1.2,
        "pitch_shift": -0.173,
        "pitch_range": 1.0,
        "sentence_silence": original.get("sentence_silence", 0.4),
        "threads": original.get("threads", 3),
    }
    result["processing"] = {**raw.get("processing", {}), "audio_sample_rate": 24000,
                            "chunk_chars": 500}
    AppConfig.model_validate(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--speaker", choices=["M1", "F1"], default="M1")
    args = parser.parse_args()
    try:
        with args.old.open("r", encoding="utf-8") as source:
            candidate = migrate_config(yaml.safe_load(source), args.speaker)
        # O_EXCL never overwrites the active config or an existing backup;
        # mode 0600 prevents credentials leaking to other local users.
        fd = os.open(args.new, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as target:
                yaml.safe_dump(candidate, target, allow_unicode=True, sort_keys=False)
                target.flush()
                os.fsync(target.fileno())
        except BaseException:
            args.new.unlink(missing_ok=True)
            raise
    except Exception:
        # Validation errors or YAML snippets may contain secrets; never echo.
        parser.exit(1, "Migration failed; original config was not modified.\n")
    print("New TinyVanya configuration created; original unchanged.")


if __name__ == "__main__":
    main()
