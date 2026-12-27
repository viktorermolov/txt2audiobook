import unittest
from scripts.migrate_config import migrate_config
from app.config import AppConfig
from app.pipeline.clean import clean_text
from app.pipeline.synth import MODEL_ID


class MigrationTests(unittest.TestCase):
    def test_legacy_migration_preserves_secrets_paths_and_assembly_tempo(self):
        old = {"telegram": {"bot_token": "test-secret", "allowed_user_id": 12},
               "tts": {"model": "v5_5_ru", "speaker": "eugene", "sample_rate": 48000,
                       "put_accent": True, "put_yo": True, "threads": 2},
               "processing": {"audio_bitrate": "64k", "audio_sample_rate": 48000, "tempo": 1.1},
               "paths": {"books": "/example/books"},
               "audiobookshelf": {"token": "test-abs-secret", "library_id": "library"}}
        result = migrate_config(old)
        cfg = AppConfig.model_validate(result)
        self.assertEqual((MODEL_ID, "M1", 24000), (cfg.tts.model, cfg.tts.speaker, cfg.tts.sample_rate))
        self.assertEqual(24000, cfg.processing.audio_sample_rate)
        self.assertEqual(2, cfg.tts.threads)
        self.assertEqual(1.1, cfg.processing.tempo)
        for key in ("telegram", "paths", "audiobookshelf"):
            self.assertEqual(old[key], result[key])
        self.assertEqual(48000, old["tts"]["sample_rate"])
        self.assertEqual("eugene", old["tts"]["speaker"])

    def test_migration_fails_for_unknown_config(self):
        with self.assertRaises(ValueError):
            migrate_config({"tts": {"model": "unknown"}})

    def test_native_frontend_responsible_for_ordinary_digits(self):
        # The model receives readable source text and expands it natively.
        self.assertEqual("Встреча в 15:30. 5 сантиметров.", clean_text("Встреча в 15:30. 5 см."))
