# Txt2Audiobook specification

Version 0.2.3; self-hosted CPU-only application, designed for Raspberry Pi 4 (8 GB, ARM64). The preceding development version 0.1.0 used Silero/PyTorch. No paid API or cloud TTS.

## Input and output

The owner-only Russian Telegram bot accepts TXT, EPUB, FB2, RTF, HTML and Markdown; a filesystem watcher accepts the same formats. Optional caption author/title/series/number overrides extracted metadata. Inputs are copied to a private job directory and deduplicated by SHA-256 while active. The 200 MiB input limit and archive expansion/security guards protect the host. Existing supported encodings and cover extraction remain.

Extract chapters and metadata, preserve prose in reading order and fail explicitly when a readable EPUB spine item cannot be read. Normalize whitespace, OCR mixed-script artifacts, dialogue, punctuation, unambiguous abbreviations, contextual Roman numerals, years and ordinal forms. Preserve Latin words, ordinary digits and times for the pinned TinyVanya frontend, which applies its own Russian/English pronunciation, stress and ё. Preserve explicit + stress (including converted combining acute). Raw chapter titles remain in the table of contents; the spoken version is normalized separately.

## Synthesis

One active conversion on ONNX Runtime CPU, TinyVanya 0.4.14 (source commit 4c2bd5ccae1fd397c192d4bcb2d9962a2c6acc20). Both graphs and matching metadata and wheel are pinned by SHA-256 and shipped in the read-only release image; no runtime downloads or PyTorch. ONNX Runtime 1DS telemetry is disabled before initialization. M1 is preferred (male); F1 optional. Output native mono 24 kHz; voice speed 1.2, pitch shift -0.173, pitch range 1.0, 3 threads and 0.4 s chunk pause by default. Raspberry Pi uses its stock firmware thermal management, as with the previous Silero engine. The persisted work plan keeps chapter boundaries; frontend splits large requests to its native window. If the pinned frontend rejects a spoken token's accent, retry with a localized pronunciation spelling that keeps its letters and leaves supported tokens intact; do not modify the stored plan, voice identity or cached audio. Unrecoverable accent errors fail immediately without repeating an identical request. Other failed spoken chunks are retried and then fail the job, retaining good chunks; markup-only chunks may be intentional silence.

Cache manifests include engine/model/metadata hash, plan hash, effective voice, speed, pitch, rate and pause. Legacy or nonmatching caches cannot mix with new speech. Unfinished legacy jobs re-extract retained source and rebuild the plan; READY/DONE bytes and existing library items are unchanged. A new job can read English words directly; other languages are not an advertised capability. Absolute long-form quality and Pi speed require physical measurement; no model-card benchmark is a Pi guarantee.

## Assembly and library

Assemble a single M4B (AAC-LC 64 kbps mono at 24 kHz) with chapters when present, title/author/series and optional extracted embedded cover. Playback tempo is independently configurable; retain old output files until successful reconstruction. Persist narrator from the actual rendered book; legacy metadata without narrator is labeled Silero, not the current voice. The library folder and receipt use job ID and content hash and are fsynced/renamed atomically. Audiobookshelf watches the shared library and has a scheduled scan fallback. A non-admin API key polls indexing, and only after the book is indexed with nonzero duration and all audio files does Telegram receive the link. READY retries are separate from the conversion queue; DONE books are not automatically republished, even after deletion from ABS. Explicit restore requires owner confirmation.

## Runtime and release

SQLite-backed durable job queue: queued → extracting → cleaning → synthesizing → assembling → ready → delivering → done, with failed/cancelled alternatives and restart recovery. State and library stay in private bind mounts. One converter, no competing Telegram pollers or changes to the running ABS/tunnel during a converter-only update. Current Audiobookshelf support remains the hardened 2.37.0 derivative; 3.x is a separate migration with backup and compatibility tests. Production runs the signed ARM64 GHCR digest for an approved GitHub Release; no build on Pi needed. User-visible additions bump minor before 1.0; fixes patch. See AGENTS for approvals and OPS for deployment.
