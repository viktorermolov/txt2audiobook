import importlib.util
import sys
import tempfile
import types
import unittest
import wave
from importlib.machinery import ModuleSpec
from pathlib import Path
from unittest.mock import patch

# synth imports clean, which imports num2words. Audio unit tests do not need
# normalization and must run on a host without the container dependencies.
_STUBBED_NUM2WORDS = (
    "num2words" not in sys.modules and importlib.util.find_spec("num2words") is None
)
if _STUBBED_NUM2WORDS:
    module = types.ModuleType("num2words")
    module.__spec__ = ModuleSpec("num2words", loader=None)
    module.num2words = lambda value, **_: str(value)
    sys.modules["num2words"] = module

from app.pipeline import assemble, synth  # noqa: E402 - temporary dependency stub above
RealTinyVanyaEngine = synth._TinyVanyaEngine

if _STUBBED_NUM2WORDS:
    del sys.modules["num2words"]


def write_wav(path: Path, *, rate: int = 24000, frames: int = 24000,
              amplitude: int = 4096) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(amplitude.to_bytes(2, "little", signed=True) * frames)


class FakeEngine:
    calls: list[str] = []
    fail_texts: set[str] = set()
    silent_once: set[str] = set()

    def __init__(self, *_):
        pass

    def filter_text(self, text: str) -> str:
        return text

    def synth_to_wav(self, text: str, out: Path, *, sample_rate: int, **_) -> None:
        self.calls.append(text)
        if text in self.fail_texts:
            raise RuntimeError("fake TTS failure")
        if text in self.silent_once:
            self.silent_once.remove(text)
            write_wav(out, rate=sample_rate, amplitude=0)
            return
        write_wav(out, rate=sample_rate)


class AudioTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeEngine.calls = []
        FakeEngine.fail_texts = set()
        FakeEngine.silent_once = set()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model = self.root / "m1.onnx"
        self.model.write_bytes(b"fake model")
        self.audio = self.root / "audio"
        self.plan = [
            synth.Chunk(0, 0, "Первая", "первый фрагмент"),
            synth.Chunk(1, 1, "Вторая", "второй фрагмент"),
            synth.Chunk(2, 1, None, "третий фрагмент"),
        ]
        self.engine = patch.object(synth, "_TinyVanyaEngine", FakeEngine)
        self.engine.start()

    def tearDown(self) -> None:
        self.engine.stop()
        self.tmp.cleanup()

    def synthesize(self, plan=None, **kwargs):
        return synth.synthesize_plan(
            plan or self.plan,
            self.model,
            self.audio,
            sample_rate=24000,
            retries=0,
            **kwargs,
        )

    def test_cache_is_tied_to_settings_and_legacy_wavs_are_invalidated(self) -> None:
        self.audio.mkdir()
        write_wav(self.audio / "chunk_00000.wav")  # no manifest: legacy cache
        self.synthesize()
        self.assertEqual(3, len(FakeEngine.calls))

        FakeEngine.calls = []
        self.synthesize()
        self.assertEqual([], FakeEngine.calls)

        self.synthesize(sentence_silence=0.7)
        self.assertEqual(3, len(FakeEngine.calls))

    def test_failed_speech_is_never_cached_as_silence_and_resumes(self) -> None:
        FakeEngine.fail_texts = {"второй фрагмент"}
        with self.assertRaisesRegex(synth.SynthError, "Фрагмент 2 из 3"):
            self.synthesize()
        self.assertTrue((self.audio / "chunk_00000.wav").exists())
        self.assertFalse((self.audio / "chunk_00001.wav").exists())
        self.assertFalse((self.audio / "silenced.json").exists())
        FakeEngine.fail_texts.clear()
        FakeEngine.calls = []
        self.synthesize()
        self.assertEqual(["второй фрагмент", "третий фрагмент"], FakeEngine.calls)

    def test_speed_pitch_and_model_identity_invalidate_cache(self) -> None:
        self.synthesize()
        FakeEngine.calls = []
        self.synthesize(speed=1.1, pitch_shift=-0.1)
        self.assertEqual(3, len(FakeEngine.calls))
        FakeEngine.calls = []
        with patch.dict(synth._MODEL_SHA256_ALLOWLIST, {"m1.json": "a" * 64}):
            self.synthesize(speed=1.1, pitch_shift=-0.1)
        self.assertEqual(3, len(FakeEngine.calls))

    def test_cancellation_precedes_cache_hit(self) -> None:
        self.synthesize()
        with self.assertRaises(synth.SynthCancelled):
            self.synthesize(cancel_check=lambda: True)

    def test_systematic_failure_does_not_create_silent_book(self) -> None:
        FakeEngine.fail_texts = {"единственный"}
        one = [synth.Chunk(0, 0, None, "единственный")]
        with self.assertRaises(synth.SynthError):
            self.synthesize(plan=one)
        self.assertFalse((self.audio / "chunk_00000.wav").exists())

    def test_first_failed_speech_aborts_before_later_chunks(self) -> None:
        FakeEngine.fail_texts = {"первый фрагмент"}
        with self.assertRaisesRegex(synth.SynthError, "Фрагмент 1 из 3"):
            self.synthesize()
        self.assertEqual(["первый фрагмент"], FakeEngine.calls)
        self.assertFalse((self.audio / "chunk_00000.wav").exists())

    def test_wav_validation_requires_expected_pcm_payload(self) -> None:
        path = self.root / "bad.wav"
        write_wav(path)
        self.assertTrue(synth._wav_is_valid(path, 24000))
        self.assertFalse(synth._wav_is_valid(path, 48000))
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(8000)
            output.writeframes(b"\x00\x10" + b"\x00\x00" * 7999)
        self.assertFalse(synth._wav_is_valid(path, 8000, require_speech=True))
        write_wav(path)
        raw = path.read_bytes()
        path.write_bytes(raw[:-16])
        self.assertFalse(synth._wav_is_valid(path, 8000))

    def test_silent_cached_wav_is_repaired_without_invalidating_manifest(self) -> None:
        self.synthesize()
        silent = self.audio / "chunk_00001.wav"
        write_wav(silent, amplitude=0)
        FakeEngine.calls = []

        self.synthesize()

        self.assertEqual(["второй фрагмент"], FakeEngine.calls)
        self.assertTrue(synth._wav_is_valid(
            silent, 24000, require_speech=True, tail_frames=9600,
        ))

    def test_empty_speech_wav_is_retried(self) -> None:
        FakeEngine.silent_once = {"второй фрагмент"}
        synth.synthesize_plan(
            self.plan, self.model, self.audio, sample_rate=24000, retries=1,
        )
        self.assertEqual(2, FakeEngine.calls.count("второй фрагмент"))
        self.assertFalse((self.audio / "silenced.json").exists())

    def test_only_punctuation_may_intentionally_pause(self) -> None:
        plan = [self.plan[0], synth.Chunk(1, 0, None, "— …"), self.plan[2]]
        self.synthesize(plan)
        self.assertEqual(["первый фрагмент", "третий фрагмент"], FakeEngine.calls)
        self.assertTrue(synth._wav_is_valid(self.audio / "chunk_00001.wav", 24000))
        FakeEngine.calls = []
        self.synthesize(plan)
        self.assertEqual([], FakeEngine.calls)

    def test_model_nonfinite_samples_are_rejected_before_pcm_conversion(self) -> None:
        import numpy as np
        engine = object.__new__(RealTinyVanyaEngine)
        engine.model = types.SimpleNamespace(speak=lambda *a, **kw: np.full(24000, np.nan, dtype=np.float32))
        engine.speaker = "M1"
        out = self.root / "nonfinite.wav"
        with self.assertRaisesRegex(synth.SynthError, "некорректные значения"):
            engine.synth_to_wav("текст", out, sample_rate=24000, speed=1.2,
                                pitch_shift=-0.173, pitch_range=1.0, sentence_silence=0.4)
        self.assertFalse(out.exists())

    def test_native_frontend_receives_mixed_text_and_voice_controls_without_filtering(self) -> None:
        import numpy as np
        from unittest.mock import Mock
        speak = Mock(return_value=np.full(24000, 0.25, dtype=np.float32))
        engine = object.__new__(RealTinyVanyaEngine)
        engine.model = types.SimpleNamespace(speak=speak)
        engine.speaker = "M1"
        text = "Первое предложение. Hello, world! Встреча в 15:30."
        out = self.root / "mixed.wav"
        engine.synth_to_wav(text, out, sample_rate=24000, speed=1.2,
                            pitch_shift=-0.173, pitch_range=1.0, sentence_silence=0.4)
        speak.assert_called_once_with(text, voice="M1", speed=1.2, pitch_shift=-0.173, pitch_range=1.0)
        with wave.open(str(out)) as audio:
            self.assertEqual(33600, audio.getnframes())

    def test_model_error_not_converted_to_audio(self) -> None:
        from unittest.mock import Mock
        speak = Mock(side_effect=ValueError("unknown phoneme"))
        engine = object.__new__(RealTinyVanyaEngine)
        engine.model = types.SimpleNamespace(speak=speak)
        engine.speaker = "M1"
        with self.assertRaises(ValueError):
            engine.synth_to_wav("Одно. Два.", self.root / "x.wav", sample_rate=24000,
                                speed=1.2, pitch_shift=-0.173, pitch_range=1.0, sentence_silence=0)
        self.assertEqual(1, speak.call_count)
        self.assertFalse((self.root / "x.wav").exists())

    def test_rejected_accents_recover_and_resume_without_changing_plan_or_cache(self) -> None:
        import numpy as np
        from tiny_vanya.text import UnsupportedAccent

        rejected = {"К-как-то", "пра-пра-кто-то", "кое-то", "по-другому-то", "как-т+о"}
        expected = "К, как-то пра пра кто-то кое то по-другому то как-то; к+ак-то, Hello!"
        original = "К-как-то пра-пра-кто-то кое-то по-другому-то как-т+о; к+ак-то, Hello!"
        plan = [self.plan[0], synth.Chunk(1, 1, "Вторая", original), self.plan[2]]
        # Simulate v0.2.2 failing with an intact prefix and unchanged manifest.
        FakeEngine.fail_texts = {original}
        with self.assertRaises(synth.SynthError):
            self.synthesize(plan=plan)
        prefix = self.audio / "chunk_00000.wav"
        previous = prefix.read_bytes(), prefix.stat().st_mtime_ns
        manifest = (self.audio / synth._CACHE_FILE).read_bytes()
        calls = []

        def pronounce(value, **_):
            if value in rejected:
                raise UnsupportedAccent(value)
            return types.SimpleNamespace(unknown=())

        def speak(value, **_):
            calls.append(value)
            if value == original:
                raise UnsupportedAccent("private input")
            return np.full(24000, 0.25, dtype=np.float32)

        engine = object.__new__(RealTinyVanyaEngine)
        engine.model = types.SimpleNamespace(speak=speak, pronunciations={}, frontend="mock")
        engine.speaker = "M1"
        with patch.object(synth, "_TinyVanyaEngine", return_value=engine), \
             patch("tiny_vanya.text.phonemize", side_effect=pronounce):
            output = self.synthesize(plan=plan)
        self.assertEqual([original, expected, self.plan[2].text], calls)
        self.assertEqual(previous, (prefix.read_bytes(), prefix.stat().st_mtime_ns))
        self.assertEqual(manifest, (self.audio / synth._CACHE_FILE).read_bytes())
        self.assertEqual(original, plan[1].text)
        self.assertEqual(3, len(output))

    def test_unrecoverable_accent_is_not_retried_or_converted_to_silence(self) -> None:
        from unittest.mock import Mock
        from tiny_vanya.text import UnsupportedAccent

        engine = object.__new__(RealTinyVanyaEngine)
        speak = Mock(side_effect=UnsupportedAccent("private input"))
        engine.model = types.SimpleNamespace(speak=speak, pronunciations={}, frontend="mock")
        engine.speaker = "M1"
        with patch.object(synth, "_TinyVanyaEngine", return_value=engine), \
             patch("tiny_vanya.text.phonemize", side_effect=UnsupportedAccent("private input")), \
             self.assertLogs("synth", level="WARNING") as logs:
            with self.assertRaisesRegex(synth.SynthError, "Фрагмент 1 из 3"):
                synth.synthesize_plan(self.plan, self.model, self.audio, retries=2)
        self.assertEqual(1, speak.call_count)
        self.assertFalse((self.audio / "chunk_00000.wav").exists())
        self.assertNotIn("private input", "\n".join(logs.output))

    def test_part_metadata_uses_title_from_full_plan(self) -> None:
        info = assemble._ChunkInfo(self.plan[2], self.root / "x.wav", 1.0)
        meta = assemble._build_ffmeta(
            [info], "Книга", None, True, 2, 2,
            chapter_titles=assemble._chapter_titles(self.plan),
        )
        self.assertIn("title=Вторая", meta)
        self.assertNotIn("title=Глава 1", meta)

    def test_run_ffmpeg_cancellation_terminates_and_removes_temporary_output(self) -> None:
        class RunningProcess:
            def __init__(self, *_args, **_kwargs):
                self.returncode = None
                self.terminated = False

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True
                self.returncode = -15

            def communicate(self, **_):
                return "", ""

        wav = self.root / "source.wav"
        write_wav(wav)
        meta = self.root / "meta.txt"
        meta.write_text(";FFMETADATA1\n", encoding="utf-8")
        out = self.root / "out.m4b.part"
        out.write_bytes(b"partial")
        checks = iter([False, True])
        with patch.object(assemble.subprocess, "Popen", RunningProcess):
            with self.assertRaises(assemble.AssembleCancelled):
                assemble._run_ffmpeg(
                    [wav], meta, out, "64k", 8000, False, self.root,
                    cancel_check=lambda: next(checks),
                )
        self.assertFalse(out.exists())

    def test_assemble_replaces_final_only_after_success(self) -> None:
        wav = self.root / "source.wav"
        write_wav(wav, rate=8000, frames=8000)
        final = self.root / "output" / "book.m4b"
        final.parent.mkdir()
        final.write_bytes(b"previous")

        def fake_ffmpeg(_wavs, _meta, output, *_args, **_kwargs):
            output.write_bytes(b"new")

        with patch.object(assemble, "_run_ffmpeg", fake_ffmpeg), patch.object(assemble, "_verify_m4b"):
            outputs = assemble.assemble(
                [self.plan[0]], [wav], final.parent, "book",
                title="Книга", author=None, sample_rate=8000, max_part_mib=1,
                work_dir=self.root / "work",
            )
        self.assertEqual([final], outputs)
        self.assertEqual(b"new", final.read_bytes())

    def test_invalid_m4b_does_not_replace_existing_final(self):
        wav = self.root / "source.wav"
        write_wav(wav)
        final = self.root / "output" / "book.m4b"
        final.parent.mkdir()
        final.write_bytes(b"previous")
        def fake_ffmpeg(_wavs, _meta, output, *_args, **_kwargs):
            output.write_bytes(b"not an m4b")
        with patch.object(assemble, "_run_ffmpeg", fake_ffmpeg):
            with self.assertRaises(assemble.AssembleError):
                assemble.assemble([self.plan[0]], [wav], final.parent, "book",
                                  title="Книга", author=None, work_dir=self.root / "work")
        self.assertEqual(b"previous", final.read_bytes())

    def test_default_assembly_never_splits_a_huge_book(self) -> None:
        wavs = [self.root / "first.wav", self.root / "second.wav"]
        calls: list[list[Path]] = []

        def fake_ffmpeg(paths, _meta, output, *_args, **_kwargs):
            calls.append(paths)
            output.write_bytes(b"single m4b")

        with (
            patch.object(assemble, "_wav_duration", return_value=1_000_000_000.0),
            patch.object(assemble, "_run_ffmpeg", fake_ffmpeg),
            patch.object(assemble, "_verify_m4b"),
        ):
            outputs = assemble.assemble(
                self.plan[:2], wavs, self.root / "output", "book",
                title="Книга", author=None, sample_rate=8000,
                work_dir=self.root / "work",
            )

        self.assertEqual([self.root / "output" / "book.m4b"], outputs)
        self.assertEqual([wavs], calls)


if __name__ == "__main__":
    unittest.main()
