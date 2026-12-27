"""Release-bundled ONNX graph and frontend metadata integrity."""
import hashlib
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app.pipeline import synth


class ModelIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.models = Path(self.tmp.name)
        self.graph = self.models / "m1.onnx"
        self.meta = self.models / "m1.json"
        self.graph.write_bytes(b"verified graph")
        self.meta.write_bytes(b"verified metadata")
        self.pins = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.graph, self.meta)}
        self.allowlist = patch.dict(synth._MODEL_SHA256_ALLOWLIST, self.pins, clear=True)
        self.allowlist.start()
        synth._MODEL_HASH_CACHE.clear()

    def tearDown(self):
        self.allowlist.stop()
        synth._MODEL_HASH_CACHE.clear()
        self.tmp.cleanup()

    def test_app_disables_all_1ds_telemetry_before_native_import(self):
        # A fresh process simulates import before ONNX Runtime initialization.
        result = subprocess.run(
            [sys.executable, "-c", "import app, os, sys; "
             "assert 'onnxruntime' not in sys.modules; "
             "assert os.environ['ORT_DISABLE_TELEMETRY'] == '1'"],
            env={**os.environ, "ORT_DISABLE_TELEMETRY": "0"},
            capture_output=True, text=True,
        )
        self.assertEqual(0, result.returncode, result.stderr)

    def test_both_artifacts_verified_before_use(self):
        self.assertEqual(self.graph, synth.ensure_voice(synth.MODEL_ID, "M1", self.models))
        self.meta.write_bytes(b"wrong metadata")
        with self.assertRaisesRegex(synth.SynthError, "Контрольная сумма"):
            synth.ensure_voice(synth.MODEL_ID, "M1", self.models)

    def test_unknown_model_or_voice_never_resolves_path(self):
        for model, voice in (("../../wrong", "M1"), (synth.MODEL_ID, "../../wrong")):
            with self.assertRaisesRegex(synth.SynthError, "Неподдерживаемая"):
                synth.ensure_voice(model, voice, self.models)

    def test_same_size_graph_replacement_rehashed(self):
        synth.ensure_voice(synth.MODEL_ID, "M1", self.models)
        self.graph.write_bytes(b"x" * len(b"verified graph"))
        with self.assertRaisesRegex(synth.SynthError, "Контрольная сумма"):
            synth.ensure_voice(synth.MODEL_ID, "M1", self.models)

    def test_missing_graph_or_metadata_fails_without_download(self):
        self.meta.unlink()
        with self.assertRaisesRegex(synth.SynthError, "отсутствует"):
            synth.ensure_voice(synth.MODEL_ID, "M1", self.models)
        self.assertFalse(self.meta.exists())

    def test_symlink_rejected_even_with_valid_content(self):
        target = self.models / "other.onnx"
        self.graph.rename(target)
        self.graph.symlink_to(target)
        with self.assertRaisesRegex(synth.SynthError, "символической ссылкой"):
            synth.ensure_voice(synth.MODEL_ID, "M1", self.models)

    def test_corrupt_metadata_rejected_before_native_loader(self):
        self.meta.write_bytes(b"corrupt")
        loader = Mock()
        module = types.SimpleNamespace(Speech=loader)
        with patch.dict("sys.modules", {"tiny_vanya.onnx_infer": module}):
            with self.assertRaises(synth.SynthError):
                synth._TinyVanyaEngine(self.graph, "M1", 3)
        loader.assert_not_called()

    def test_native_loader_uses_requested_threads_and_verified_graph(self):
        loader = Mock(return_value=types.SimpleNamespace(config={"sample_rate": 24000}))
        with patch.dict("sys.modules", {"tiny_vanya.onnx_infer": types.SimpleNamespace(Speech=loader)}):
            synth._TinyVanyaEngine(self.graph, "M1", 3)
        loader.assert_called_once_with(self.graph, threads=3)

    def test_mismatched_voice_rejected_before_native_loader(self):
        with self.assertRaisesRegex(synth.SynthError, "не соответствует"):
            synth._TinyVanyaEngine(self.graph, "F1", 3)
