# Testing

Run on a clean checkout with the release image. The real smoke defaults to three synthesis threads; pass `--threads N` to match the deployment explicitly. The 512 MiB converter /tmp accommodates its free-space guard, and real jobs continue to use disk-backed work. GitHub CI uses the free standard public native ARM64 runner and no external credentials or live services.

```sh
docker buildx build --platform linux/arm64 --load -t txt2audiobook:test .
docker run --rm --network none --cpus 3 --memory 6g --read-only --tmpfs /tmp:rw,exec,nosuid,nodev,size=512m \
  --user 1002:1002 --cap-drop ALL --security-opt no-new-privileges \
  -v "$PWD/tests:/app/tests:ro" txt2audiobook:test python -m unittest discover -s tests -v
for voice in M1 F1; do
  docker run --rm --network none --cpus 3 --memory 6g --read-only --tmpfs /tmp:rw,exec,nosuid,nodev,size=512m \
    --user 1002:1002 --cap-drop ALL --security-opt no-new-privileges \
    txt2audiobook:test python -m scripts.smoke_offline --speaker "$voice"
done
```

The unit suite covers ingestion, legacy encodings, EPUB/FB2 order, normalization/Roman numerals, metadata, model integrity and configuration migration, cancellation/resume, invalid/silent/non-finite audio, chapter/cover assembly, SQLite durability, owner-only commands and publication retries. Offline real-model smoke generates an EPUB with Russian and English, time, dates, ordinals and two chapters, includes real rejected hyphen/stress patterns, verifies a chaptered 24 kHz mono AAC M4B through ffprobe and no missing speech. Regression tests verify recovery without changing the persisted plan or invalidating valid cached chunks. Run the exact published digest before deploying. Both voice checks must pass, no skipped coverage for the pinned backend. Local x86 testing is useful but not evidence of native ARM64 or Pi timing.

For deployment, test separately on the Pi using isolated temporary data, a public-domain or original sample, no live Telegram and no writes to the production library. Compare time/speech duration, peak RSS, temperature and completeness against Silero under the same CPU quota; inspect actual spoken sample for accent, pronunciation, pauses and stable voice. Do not start a heavy benchmark concurrently with an active conversion or without owner authorization. Real service verification is separate from CI; `scripts/smoke_telegram.py` and `scripts/verify_public.py` touch live services and must be explicitly authorized.

Release gating: a successful main CI run on the current commit changing `RELEASE` is required for automatic publishing; other pushes, PR runs, unsuccessful CI and stale commits do not publish. The marker must match the app version.
