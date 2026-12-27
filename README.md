# Txt2Audiobook

A self-hosted, offline Russian ebook-to-audiobook converter for Raspberry Pi 4 (ARM64) and other compatible ARM64 Linux hosts. Send a book to a private Telegram bot or place it in an input directory; the converter turns it into one chaptered M4B and adds it to Audiobookshelf.

- TXT, EPUB, FB2, RTF, HTML and Markdown.
- TinyVanya 0.4.14 on CPU via ONNX Runtime, with two fixed voices (M1 male, F1 female) and Russian/English text support.
- Russian punctuation, contextual stress/ё, abbreviations, dates, ordinal and contextual Roman numeral handling.
- Durable queue, restart-safe audio chunks, original chapter boundaries, metadata and optional embedded artwork. A failed speech fragment remains retryable rather than being silently omitted.
- Local processing; no cloud TTS or developer-operated service.

## Run

Requires Docker Compose, an ARM64 host, a Telegram bot and a local Audiobookshelf instance. Releases provide a signed, versioned converter image. See [Releases](https://github.com/viktorermolov/txt2audiobook/releases) and [OPS.md](OPS.md) for setup, updates and rollback.

1. Copy `config.example.yaml` to a private `data/config/config.yaml` and set your Telegram and Audiobookshelf settings.
2. Create the data directories and run the signed release as documented in OPS. Do not commit any actual credentials or books.
3. Send a supported file to the bot, optionally with caption metadata (`Автор:`, `Название:`, `Серия:`, `Номер:`). The bot sends the library item link after indexing.

`/queue`, `/status`, `/voice`, `/publish`, `/restore` and `/library` are available in the owner's private chat.

The runtime ships the exact TinyVanya ONNX models, pronunciation data and their upstream notices. Code in this repository is MIT; TinyVanya's code is Apache-2.0, and its model weights/stress dictionary are under the [Dialogs OpenRAIL license](https://huggingface.co/region23/tiny-vanya/blob/v0.4.14/LICENSE-Dialogs-OpenRAIL.md) with its use restrictions. Third-party dependencies retain their own licenses. [Model information](https://huggingface.co/region23/tiny-vanya).

Project behavior: [SPEC.md](SPEC.md).
