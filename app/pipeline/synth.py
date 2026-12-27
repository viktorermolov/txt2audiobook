"""Restart-safe local TinyVanya speech synthesis (ONNX Runtime, CPU)."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
import tempfile
import wave
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable, Optional

from ..files import replace_and_fsync
from ..log import get_logger
from .clean import clean_text, split_sentences
from .types import Document

log = get_logger("synth")

MODEL_VERSION = "0.4.14"
MODEL_ID = f"tiny-vanya-{MODEL_VERSION}"
MODEL_DIR = Path("/opt/tiny-vanya/onnx")
SAMPLE_RATE = 24000
# Both graph and accompanying metadata are required and pinned to the same release.
_MODEL_SHA256_ALLOWLIST = {
    "m1.onnx": "91c131aef9ea12692d0159130102e3f4be7903c83f5d8403faf20fee924af1f7",
    "m1.json": "207c6fda01ca01edd05cda434178994d8c9d5801816ad0feb36832089979da56",
    "f1.onnx": "a18f51254af1ee68d73e4294764b6d4f819de4d5079a2d3beb517fd85be01dc6",
    "f1.json": "8c9d12916a86f21d6bc6b80b374946bf3542b1cd02f583adff68df86dfd25e22",
}
_MODEL_HASH_CACHE: dict[str, tuple[tuple[int, ...], str]] = {}
_CACHE_SCHEMA = 2
_CACHE_FILE = "synthesis-cache.json"
_SILENCED_FILE = "silenced.json"  # removed legacy ledger


class SynthError(Exception):
    """Speech synthesis failure (shown to the user, Russian message)."""


class _PermanentAccentError(SynthError):
    """The pinned pronunciation frontend rejected text after local recovery."""


class SynthCancelled(SynthError):
    """Internal signal: the user cancelled synthesis."""


def _signature(st: os.stat_result) -> tuple[int, ...]:
    if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
        raise SynthError("Файл модели повреждён или является символической ссылкой")
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _verify_model_file(path: Path) -> str:
    expected = _MODEL_SHA256_ALLOWLIST.get(path.name)
    if not expected:
        raise SynthError("Неподдерживаемый файл модели TinyVanya")
    try:
        before = _signature(path.lstat())
        key = str(path.absolute())
        cached = _MODEL_HASH_CACHE.get(key)
        if cached and cached[0] == before and cached[1] == expected:
            return expected
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
            if _signature(os.fstat(f.fileno())) != before:
                raise SynthError("Файл модели изменился перед загрузкой")
            digest = sha256()
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
            if _signature(os.fstat(f.fileno())) != before or _signature(path.lstat()) != before:
                raise SynthError("Файл модели изменился во время проверки")
        if digest.hexdigest() != expected:
            raise SynthError("Контрольная сумма модели TinyVanya не совпадает")
        _MODEL_HASH_CACHE[key] = (before, expected)
        return expected
    except OSError as e:
        raise SynthError("Файл модели TinyVanya отсутствует или недоступен") from e


def ensure_voice(model_id: str, speaker: str, models_dir: Path | None = None) -> Path:
    """Use the bundled, verified model; never download executable code at runtime."""
    if model_id != MODEL_ID or speaker not in {"M1", "F1"}:
        raise SynthError("Неподдерживаемая модель или голос TinyVanya")
    directory = models_dir if models_dir is not None else MODEL_DIR
    path = Path(directory) / f"{speaker.lower()}.onnx"
    _verify_model_file(path)
    _verify_model_file(path.with_suffix(".json"))
    return path


# ---------------------------------------------------------------------
# Chunk planning
# ---------------------------------------------------------------------

@dataclass
class Chunk:
    index: int
    chapter_index: int
    chapter_title: Optional[str]
    text: str


def build_plan(doc: Document, chunk_chars: int) -> list[Chunk]:
    """Split each chapter's text into ~chunk_chars chunks on sentence
    boundaries. Chapter boundaries are preserved for M4B chapter marks.

    A bounded persisted chunk limits memory and permits progress/cancellation.
    TinyVanya additionally splits each chunk at its native model window."""
    chunks: list[Chunk] = []
    idx = 0
    # Bound working chunks; the engine splits further as necessary.
    hard_max = max(chunk_chars, 200) + 200
    for ch_i, chapter in enumerate(doc.chapters):
        # Prepend the chapter title so it is spoken before the body. The
        # spoken form goes through clean_text — titles bypass the body
        # cleaning, yet digits/roman numerals ("Глава 1", "Глава XIV") are
        # normalized for speech separately. plan.chapter_title keeps the raw title for the M4B TOC.
        body = chapter.text
        if chapter.title:
            spoken_title = clean_text(chapter.title, heading=True)
            if spoken_title:
                body = f"{spoken_title}.\n{body}"
        sentences = split_sentences(body)
        if not sentences:
            continue
        buf: list[str] = []
        buf_len = 0
        first_in_chapter = True

        def flush(first: bool) -> bool:
            nonlocal idx, buf, buf_len
            if not buf:
                return first
            chunks.append(
                Chunk(idx, ch_i,
                      chapter.title if first else None,
                      " ".join(buf))
            )
            idx += 1
            buf, buf_len = [], 0
            return False

        for sent in sentences:
            for piece in _hard_split(sent, hard_max):
                if buf and buf_len + len(piece) + 1 > chunk_chars:
                    first_in_chapter = flush(first_in_chapter)
                buf.append(piece)
                buf_len += len(piece) + 1
        first_in_chapter = flush(first_in_chapter)
    if not chunks:
        raise SynthError("Нет текста для синтеза после разбиения на чанки")
    return chunks


def _hard_split(sentence: str, hard_max: int) -> list[str]:
    """Break a monstrous single sentence into <=hard_max pieces.

    Prefer word boundaries; if OCR/glue leaves a single huge token, split that
    token too so no single work chunk gets an oversized input.
    """
    if len(sentence) <= hard_max:
        return [sentence]
    pieces: list[str] = []
    words = sentence.split(" ")
    cur: list[str] = []
    cur_len = 0

    def flush() -> None:
        nonlocal cur, cur_len
        if cur:
            pieces.append(" ".join(cur))
            cur, cur_len = [], 0

    for w in words:
        if len(w) > hard_max:
            flush()
            pieces.extend(w[i:i + hard_max] for i in range(0, len(w), hard_max))
            continue
        if cur and cur_len + len(w) + 1 > hard_max:
            flush()
        cur.append(w)
        cur_len += len(w) + 1
    flush()
    return pieces


def save_plan(plan: list[Chunk], path: Path) -> None:
    _atomic_write_text(
        path,
        json.dumps([asdict(c) for c in plan], ensure_ascii=False, indent=1),
    )


def load_plan(path: Path) -> list[Chunk]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise SynthError("Повреждённый план озвучивания")
    plan = [Chunk(**c) for c in data]
    previous_chapter = -1
    for index, chunk in enumerate(plan):
        if (type(chunk.index) is not int or chunk.index != index
                or type(chunk.chapter_index) is not int
                or chunk.chapter_index < 0 or chunk.chapter_index < previous_chapter
                or not isinstance(chunk.text, str) or not chunk.text.strip()
                or (chunk.chapter_title is not None and not isinstance(chunk.chapter_title, str))):
            raise SynthError("Повреждённый план озвучивания")
        previous_chapter = chunk.chapter_index
    return plan


# ---------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------

def _atomic_write_text(path: Path, text: str) -> None:
    """Write a small JSON/text record without leaving a partial resume file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".record-", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with open(fd, "w", encoding="utf-8") as f:
            f.write(text)
        # fsync payload and directory: a power cut must not leave an empty
        # cache manifest, whose mismatch on resume discards every chunk.
        replace_and_fsync(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _wav_is_valid(
    path: Path, expected_rate: int | None = None, *,
    require_speech: bool = False, tail_frames: int = 0,
) -> bool:
    """Check the actual PCM payload, not merely a readable WAV header."""
    if not path.exists() or path.stat().st_size <= 44:
        return False
    try:
        with wave.open(str(path), "rb") as w:
            channels = w.getnchannels()
            sample_width = w.getsampwidth()
            rate = w.getframerate()
            frames = w.getnframes()
            if (
                channels != 1
                or sample_width != 2
                or rate <= 0
                or (expected_rate is not None and rate != expected_rate)
                or w.getcomptype() != "NONE"
                or frames <= 0
            ):
                return False
            pcm = w.readframes(frames)
            if len(pcm) != frames * channels * sample_width or w.readframes(1):
                return False
            if require_speech:
                speech_frames = frames - tail_frames
                if speech_frames < max(1, rate // 12):
                    return False
                samples = memoryview(pcm)[:speech_frames * 2].cast("h")
                voiced = 0
                for sample in samples:
                    if abs(sample) >= 64:
                        voiced += 1
                        if voiced >= max(1, rate // 50):
                            break
                else:
                    return False
            return True
    except Exception:
        return False


def _plan_digest(plan: list[Chunk]) -> str:
    payload = json.dumps(
        [asdict(chunk) for chunk in plan],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def _model_identity(model_path: Path) -> dict[str, object]:
    # ensure_voice verifies these exact immutable files before any cache use.
    # Include both graph and pronunciation metadata; a code/model upgrade never
    # mixes old audio with new chunks. No inode identity ties cache to container.
    return {
        "engine": MODEL_ID,
        "graph_sha256": _MODEL_SHA256_ALLOWLIST.get(model_path.name),
        "metadata_sha256": _MODEL_SHA256_ALLOWLIST.get(model_path.with_suffix(".json").name),
    }


def _cache_manifest(
    plan: list[Chunk], model_path: Path, *, speaker: str, sample_rate: int,
    speed: float, pitch_shift: float, pitch_range: float, sentence_silence: float,
) -> dict[str, object]:
    return {
        "schema": _CACHE_SCHEMA,
        "plan_sha256": _plan_digest(plan),
        "model": _model_identity(model_path),
        "speaker": speaker, "sample_rate": sample_rate,
        "speed": speed, "pitch_shift": pitch_shift, "pitch_range": pitch_range,
        "sentence_silence": sentence_silence,
    }


def _load_json(path: Path) -> object | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _invalidate_audio_cache(audio_dir: Path) -> None:
    # A missing manifest is a legacy cache: its voice/settings are unknowable.
    # Only own chunk files are removed; callers may keep unrelated diagnostics.
    for path in audio_dir.glob("chunk_*.wav"):
        path.unlink(missing_ok=True)
    for path in audio_dir.glob("chunk_*.wav.part"):
        path.unlink(missing_ok=True)
    (audio_dir / _SILENCED_FILE).unlink(missing_ok=True)


def _prepare_cache(audio_dir: Path, manifest: dict[str, object]) -> None:
    marker = audio_dir / _CACHE_FILE
    existing = _load_json(marker)
    if existing != manifest:
        _invalidate_audio_cache(audio_dir)
        _atomic_write_text(
            marker,
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=1),
        )


def _validate_synthesis_args(
    sample_rate: int, retries: int, sentence_silence: float, threads: int,
    disk_min_free_mib: int, speed: float, pitch_shift: float, pitch_range: float,
) -> None:
    if sample_rate != SAMPLE_RATE:
        raise SynthError("TinyVanya поддерживает частоту 24000 Гц")
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 5:
        raise SynthError("Недопустимое число повторов синтеза")
    if not math.isfinite(sentence_silence) or not 0 <= sentence_silence <= 5:
        raise SynthError("Недопустимая пауза между фрагментами")
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 4:
        raise SynthError("Недопустимое число потоков синтеза")
    if not math.isfinite(disk_min_free_mib) or disk_min_free_mib < 0:
        raise SynthError("Минимальный свободный объём диска не может быть отрицательным")
    if not (math.isfinite(speed) and 0.25 <= speed <= 4
            and math.isfinite(pitch_shift) and abs(pitch_shift) <= 0.6
            and math.isfinite(pitch_range) and 0 <= pitch_range <= 3):
        raise SynthError("Недопустимые настройки темпа или высоты голоса")


def _has_speakable(text: str) -> bool:
    return any(c.isalnum() for c in text)


# Use only on an actual UnsupportedAccent from the pinned frontend. Ordinary
# hyphenated words, English, and valid explicit stress keep their original input.
_ACCENT_TOKEN = re.compile(r"[а-яё+\u0301]+(?:-[а-яё+\u0301]+)*", re.I)


def _repair_rejected_accents(text: str, model, phonemize, unsupported, nothing) -> str:
    def supported(value: str) -> bool:
        try:
            return not phonemize(
                value, pronunciations=model.pronunciations, frontend_name=model.frontend,
            ).unknown
        except (unsupported, nothing):
            return False

    def repair(match: re.Match) -> str:
        word = match.group()
        if not any(mark in word for mark in ("-", "+", "\u0301")):
            return word
        try:
            phonemize(word, pronunciations=model.pronunciations, frontend_name=model.frontend)
        except unsupported:
            pass
        except nothing:
            return word
        else:
            return word
        plain = word.replace("+", "").replace("\u0301", "")
        if plain != word and supported(plain):
            return plain
        parts = plain.split("-")
        if len(parts) > 1:
            # Prefer the original compound where possible; split a stutter
            # from its following word, or separate a rejected suffix.
            candidates = []
            if len(parts[0]) == 1:
                candidates.append(parts[0] + ", " + "-".join(parts[1:]))
            if len(parts) > 2:
                if parts[0].casefold() == parts[1].casefold():
                    candidates.append(" ".join(parts[:-2]) + " " + "-".join(parts[-2:]))
                candidates.append("-".join(parts[:-1]) + " " + parts[-1])
                candidates.append(" ".join(parts[:-2]) + " " + "-".join(parts[-2:]))
            candidates.append(" ".join(parts))
            for candidate in candidates:
                if supported(candidate):
                    return candidate
        return word

    return _ACCENT_TOKEN.sub(repair, text)


class _TinyVanyaEngine:
    def __init__(self, model_path: Path, speaker: str, threads: int):
        # The shipped image has a read-only root filesystem. Recheck files at
        # the loading boundary; config cannot substitute arbitrary filenames.
        _verify_model_file(model_path)
        _verify_model_file(model_path.with_suffix(".json"))
        if model_path.name != f"{speaker.lower()}.onnx":
            raise SynthError("Файл модели не соответствует выбранному голосу")
        try:
            import onnxruntime
            from tiny_vanya.onnx_infer import Speech
            onnxruntime.disable_telemetry_events()
            self.model = Speech(model_path, threads=threads)
            if self.model.config["sample_rate"] != SAMPLE_RATE:
                raise ValueError("unexpected model sample rate")
        except Exception as error:
            raise SynthError("Не удалось загрузить TinyVanya") from error
        self.speaker = speaker

    def synth_to_wav(self, text: str, out: Path, *, sample_rate: int,
                     speed: float, pitch_shift: float, pitch_range: float,
                     sentence_silence: float) -> None:
        import numpy as np

        # The native frontend handles RU/EN, punctuation, context stress and
        # window splitting. Never filter English or unknown letters silently.
        controls = dict(voice=self.speaker, speed=speed, pitch_shift=pitch_shift,
                        pitch_range=pitch_range)
        try:
            audio = self.model.speak(text, **controls)
        except ValueError as error:
            # Import lazily so ordinary audio unit tests need no native frontend.
            try:
                from tiny_vanya.text import NothingToPronounce, UnsupportedAccent, phonemize
            except ImportError:
                raise error
            if not isinstance(error, UnsupportedAccent):
                raise
            repaired = _repair_rejected_accents(
                text, self.model, phonemize, UnsupportedAccent, NothingToPronounce,
            )
            if repaired == text:
                raise _PermanentAccentError("TinyVanya не смог обработать ударение") from error
            log.warning("TinyVanya: повтор с исправленной разметкой произношения")
            try:
                audio = self.model.speak(repaired, **controls)
            except UnsupportedAccent as remaining:
                raise _PermanentAccentError("TinyVanya не смог обработать ударение") from remaining
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim != 1 or arr.size < max(1, sample_rate // 12):
            raise SynthError("TinyVanya вернул пустой или некорректный звук")
        if not np.isfinite(arr).all():
            raise SynthError("TinyVanya вернул некорректные значения звука")
        if np.count_nonzero(np.abs(arr) >= 64 / 32767) < max(1, sample_rate // 50):
            raise SynthError("TinyVanya вернул звук без речи")
        pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm.tobytes())
            if sentence_silence:
                w.writeframes(b"\x00\x00" * int(sentence_silence * sample_rate))


def synthesize_plan(
    plan: list[Chunk], model_path: Path, audio_dir: Path, *,
    speaker: str = "M1", sample_rate: int = SAMPLE_RATE, speed: float = 1.2,
    pitch_shift: float = -0.173, pitch_range: float = 1.0,
    sentence_silence: float = 0.4, threads: int = 3, retries: int = 2,
    disk_min_free_mib: int = 200,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> list[Path]:
    """Resume verified chunks; never publish a book with omitted speech."""
    audio_dir = Path(audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    _validate_synthesis_args(sample_rate, retries, sentence_silence, threads,
                             disk_min_free_mib, speed, pitch_shift, pitch_range)
    if not plan or not any(_has_speakable(chunk.text) for chunk in plan):
        raise SynthError("Нет текста для синтеза")
    if cancel_check and cancel_check():
        raise SynthCancelled()
    _prepare_cache(audio_dir, _cache_manifest(
        plan, model_path, speaker=speaker, sample_rate=sample_rate,
        speed=speed, pitch_shift=pitch_shift, pitch_range=pitch_range,
        sentence_silence=sentence_silence,
    ))
    engine: _TinyVanyaEngine | None = None
    paths = []
    tail_frames = int(sentence_silence * sample_rate)
    total = len(plan)
    for n, chunk in enumerate(plan, 1):
        if cancel_check and cancel_check():
            raise SynthCancelled()
        out = audio_dir / f"chunk_{chunk.index:05d}.wav"
        paths.append(out)
        text = chunk.text.strip()
        speech = _has_speakable(text)
        if _wav_is_valid(out, sample_rate, require_speech=speech,
                         tail_frames=tail_frames if speech else 0):
            if progress_cb:
                progress_cb(n, total)
            continue
        if n % 25 == 1:
            try:
                if shutil.disk_usage(audio_dir).free / (1024 * 1024) < disk_min_free_mib:
                    raise SynthError("Недостаточно места на диске для синтеза")
            except OSError:
                pass
        if not speech:
            # A decoration or punctuation-only line is an intentional pause,
            # not a failed text fragment. Speech chunks must never use silence.
            _write_silence(out, seconds=0.3, rate=sample_rate)
        else:
            if engine is None:
                engine = _TinyVanyaEngine(model_path, speaker, threads)
            tmp = out.with_suffix(".wav.part")
            error: Exception | None = None
            for attempt in range(retries + 1):
                if cancel_check and cancel_check():
                    raise SynthCancelled()
                try:
                    engine.synth_to_wav(text, tmp, sample_rate=sample_rate,
                                        speed=speed, pitch_shift=pitch_shift,
                                        pitch_range=pitch_range,
                                        sentence_silence=sentence_silence)
                    if not _wav_is_valid(tmp, sample_rate, require_speech=True,
                                         tail_frames=tail_frames):
                        raise SynthError("TinyVanya вернул пустой звук")
                    if cancel_check and cancel_check():
                        raise SynthCancelled()
                    replace_and_fsync(tmp, out)
                    error = None
                    break
                except SynthCancelled:
                    raise
                except _PermanentAccentError as exc:
                    error = exc
                    log.warning("Чанк %d: неподдерживаемая разметка произношения", chunk.index)
                    break
                except Exception as exc:
                    error = exc
                    # Do not print the book's text from third-party exceptions.
                    kind = type(exc).__name__
                    if isinstance(exc, OSError):
                        if "failed to map segment" in str(exc).lower():
                            kind += ": executable mapping unavailable"
                        else:
                            kind += f": errno={exc.errno}"
                    log.warning("Чанк %d: попытка %d/%d не удалась (%s)",
                                chunk.index, attempt + 1, retries + 1, kind)
                finally:
                    tmp.unlink(missing_ok=True)
            if error is not None:
                raise SynthError(
                    f"Фрагмент {chunk.index + 1} из {total} не озвучен. "
                    "Готовые фрагменты сохранены; повторите задачу."
                ) from error
        if progress_cb:
            progress_cb(n, total)
    return paths


def _write_silence(path: Path, seconds: float = 0.3, rate: int = 24000) -> None:
    frames = int(seconds * rate)
    if frames <= 0:
        raise SynthError("Длительность тишины должна быть положительной")
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"\x00\x00" * frames)
        if not _wav_is_valid(tmp, expected_rate=rate):
            raise SynthError("Не удалось записать фрагмент тишины")
        replace_and_fsync(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
