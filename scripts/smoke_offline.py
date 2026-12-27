"""Real TinyVanya/ffmpeg smoke test with temporary state and no external services."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import tempfile
import time
import resource
from pathlib import Path

from ebooklib import epub

from app.config import AppConfig
from app.state import Stage, Store
from app.worker import CancelRegistry, Worker


class RecordingNotifier:
    def notify(self, _text, _chat=None):
        pass

    def send_message(self, _text, _chat=None):
        pass


class LocalPublisher:
    def publish(self, job, _meta, **_kwargs):
        if len(job.outputs) != 1 or not Path(job.outputs[0]).is_file():
            raise AssertionError("Ожидался один готовый M4B")
        return {"url": "https://example.invalid/offline-test", "item_id": "offline-test"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, help="Development-only directory containing both pinned ONNX files and JSON metadata")
    parser.add_argument("--speaker", choices=["M1", "F1"], default="M1")
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if args.models:
        from app.pipeline import synth
        synth.MODEL_DIR = args.models
    with tempfile.TemporaryDirectory(prefix="audiobook-smoke-") as temporary:
        root = Path(temporary)
        cfg = AppConfig.model_validate({
            "telegram": {"bot_token": "offline-test", "allowed_user_id": 1},
            "tts": {"threads": args.threads, "speaker": args.speaker},
            "paths": {**{key: root / key for key in ("books", "audiobook", "state", "work", "voices")}},
            "audiobookshelf": {"library_path": root / "library"},
        })
        cfg.ensure_dirs()
        started = time.monotonic()
        book = epub.EpubBook()
        book.set_identifier("offline-quality-smoke")
        book.set_title("Проверка качества")
        book.set_language("ru")
        book.add_author("Тест сервиса")
        short = epub.EpubHtml(title="Короткий раздел", file_name="short.xhtml", lang="ru")
        short.content = "<p>Не уходи.</p>"
        main_chapter = epub.EpubHtml(title="Основной раздел", file_name="main.xhtml", lang="ru")
        main_chapter.content = (
            "<p>Это <em>не</em>правда. Длина пять сантиметров.</p>"
            "<p>Дата: 12.05.2024. Он пришёл к 5-му дому. Длина 5 см. В XIX веке. Встреча в 15:30. Он сказал Hello, world!</p>"
            "<p>К-как-то раз К-кто-нибудь сказал: пра-пра-кто-то, кое-то, по-другому-то. "
            "Как-т+о, к+ое-кто из-з+а ошибки. Но к+ак-то и кто-нибудь остались.</p>"
            "<p>Когда ветер утих, путник поднялся по лестнице, осторожно открыл старый замок, "
            "посмотрел на часы, заметил свет в дальнем окне, вспомнил разговор с другом, "
            "который обещал вернуться до заката, подумал о дороге через лес, где ещё лежал снег, "
            "оставил записку на столе, погасил свечу и тихо вышел на крыльцо, "
            "чтобы убедиться, что за воротами никого нет, прежде чем продолжить путь к реке "
            "по знакомой с детства тропе, пока синеватые сумерки постепенно сменяли золотистый вечер, "
            "а вдали, над городом, зажигались первые фонари и едва слышался звон трамвая, "
            "который возвращался в депо после долгого дня, и он улыбнулся, потому что наконец был дома.</p>"
        )
        for item in (short, main_chapter, epub.EpubNcx(), epub.EpubNav()):
            book.add_item(item)
        book.spine = [short, main_chapter]
        source = root / "sample.epub"
        epub.write_epub(str(source), book)
        store = Store(cfg.paths.state / "jobs.db")
        job = store.create_job(source.name, str(source), hashlib.sha256(source.read_bytes()).hexdigest(), 1)
        loop = asyncio.new_event_loop()
        try:
            worker = Worker(cfg, store, RecordingNotifier(), loop, CancelRegistry())
            worker.publisher = LocalPublisher()
            worker._process(job.id)
        finally:
            loop.close()
        job = store.get(job.id)
        if job.stage != Stage.DONE:
            raise AssertionError(job.error or job.delivery_error or job.stage)
        work = cfg.paths.work / str(job.id)
        # The plan includes spoken headings, which cleaned.txt stores separately.
        spoken = " ".join(chunk["text"] for chunk in json.loads((work / "plan.json").read_text()))
        if ("Не уходи." not in spoken or "неправда" not in spoken
                or "К-как-то" not in spoken or "по-другому-то" not in spoken):
            raise AssertionError("Текст EPUB потерян или изменён")
        quality = json.loads((work / "quality.json").read_text())
        if quality["silenced"] or quality["voice"] != args.speaker:
            raise AssertionError("Тестовая речь содержит пропуски")
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", "-show_chapters", "-show_streams",
             "-of", "json", job.outputs[0]], check=True, capture_output=True, text=True,
        )
        info = json.loads(probe.stdout)
        audio = next(stream for stream in info["streams"] if stream["codec_type"] == "audio")
        if len(info["chapters"]) != 2 or float(info["format"]["duration"]) <= 32:
            raise AssertionError("Главы или длительность M4B неверны")
        if audio["codec_name"] != "aac" or audio["channels"] != 1 or int(audio["sample_rate"]) != 24000:
            raise AssertionError("Параметры аудио изменились")
        print(json.dumps({"result": "ok", "files": len(job.outputs), "chapters": 2,
                          "duration": float(info["format"]["duration"]),
                          "chunks": quality["chunks"], "silenced": quality["silenced"], "threads": args.threads,
                          "wall_seconds": round(time.monotonic() - started, 3),
                          "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))


if __name__ == "__main__":
    main()
