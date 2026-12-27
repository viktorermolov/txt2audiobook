# Operations

## Existing installation

Docker Compose services: converter `audiobook`, local hardened Audiobookshelf 2.37.0 (`audiobookshelf`), optional `cloudflared` tunnel. No production hostnames or paths are stored in this public repo. The converter runs as UID/GID 1002 (override locally), read-only root, cap_drop ALL, no-new-privileges, single-file read-only config mount, private books/state/work/audiobook/library volumes; existing voice volume is retained for rollback. The converter scratch tmpfs is bounded at 512 MiB (including room for the full smoke test) and explicitly exec,nosuid,nodev because the pinned phonemizer copies its eSpeak library there and maps it with dlopen; no other mount or privilege is relaxed. Both ABS and converter must be able to write the library. Keep the ABS binding on loopback; do not expose unprotected ports. Provide private files with directories 0700 and files 0600.

Prepare directories: `data/{books,audiobook,state,work,voices,config,library,backups,abs/config,abs/metadata,abs-admin,cloudflared}` with correct service ownership. Copy `config.example.yaml` to `data/config/config.yaml`, set owner Telegram bot token/user and ABS settings. Never print actual config, tokens, database or book text. `scripts/bootstrap_abs.py` configures a library-scoped non-admin API key using separate admin credentials; mount admin directory only for the explicit bootstrap command. Harden legacy permissions with the offline `scripts/harden_data.py` only following a backup and separate approval.

## Release artifact and verification

After the code merge and green main CI, merge a separate owner-approved release PR updating `RELEASE` to match the app version. Successful main CI on that exact commit triggers Release; unrelated CI and failed/stale runs do not publish. Manual dispatch is available for an explicitly approved retry of the same release intent only. The workflow tests, builds Linux ARM64, publishes by digest (SBOM/provenance), tests exact image, signs using keyless cosign, and creates immutable version tags and a GitHub Release. Never use `latest` or rebuild a released version. Release notes record source commit and digest. The first GHCR package may be private initially; verify visibility and authorize public package visibility or configure secure access before production pull.

```sh
# Values copied from the approved GitHub Release; not bare latest.
IMAGE=ghcr.io/viktorermolov/txt2audiobook
DIGEST=sha256:<approved-digest>
SOURCE=<release-commit>
cosign verify --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity https://github.com/viktorermolov/txt2audiobook/.github/workflows/release.yml@refs/heads/main \
  --certificate-github-workflow-sha "$SOURCE" "$IMAGE@$DIGEST"
docker pull "$IMAGE@$DIGEST"
test "$(docker image inspect -f '{{.Architecture}}' "$IMAGE@$DIGEST")" = arm64
```

Run the offline smoke from TESTING on that exact image before production and again with the actual deployed configuration (matching voice and thread count). Verify the container can read the host CPU thermal-zone type and temperature before Pi deployment; synthesis pauses above 75 °C between native chunks and stops at 80 °C (or after a two-minute unsuccessful cooldown), preserving cached audio. Allow the Pi to cool between tests and monitor temperature continuously; a short smoke does not establish sustained whole-book thermal behavior. Keep limits low enough for the Pi's other services. Confirm old queue quiescent; if running, wait rather than interrupt. Production deployment is a separate approved operation.

## First migration from Silero

1. Inspect the actual compose and config version, record container IDs/start times and current image, and verify free space. Existing deployment may use a local image and different tunnel version. Do not overwrite the whole live compose from the repository; edit only converter service (and preserve all current mounts/settings).
2. After approval and an empty conversion/publication queue, stop just converter with graceful shutdown. Save old local converter image under a rollback tag and archive it. Back up the SQLite state using the SQLite backup API, verify integrity and job count; copy config and compose privately preserving permissions. Do not delete old data or voice cache.
3. Prepare new config without changing the original. Run `python -m scripts.migrate_config <old> <new> --speaker M1` inside the new verified image, mounting only the config directory privately and read/write as necessary. The tool never writes the original and creates the new file with 0600. Verify the redacted non-secret settings (M1, 24 kHz, speed 1.2, threads) and preserve old credentials/paths. Keep old file as rollback, atomically install new config with same ownership.
4. Update only converter to the exact approved digest: set `AUDIOBOOK_IMAGE=$IMAGE@$DIGEST` in deployment .env and use `image: ${AUDIOBOOK_IMAGE}`, remove converter `build:` only; preserve ABS and tunnel service definitions. `docker compose up -d --no-deps --no-build --pull never audiobook`. Compare ABS/tunnel container IDs/start times/image IDs to pre-update.
5. Verify converter startup, correct model/voice, no restart loop, Telegram and folder ingestion readiness without sending public messages, and retained job counts. Check ABS existing library and local status. Only run a real live Telegram conversion when approved. Existing books and READY/DONE outputs remain unchanged, unfinished jobs would be replanned with new normalization rather than mixing audio caches.

Rollback: stop only converter, restore the preserved config/compose/image pin, restart only converter and verify state. No schema change in 0.2.x; do not restore an older database unnecessarily (that would discard newer jobs). For later schema changes restore the matching pre-migration backup only after verifying and approving the rollback. No deletion of existing audio/library/work on rollback.

## Audiobookshelf maintenance (separate approval)

The 2.37.0 derivative pins upstream and Node image digests, updated runtime dependencies, and native SQLite verification. See `deploy/audiobookshelf/Dockerfile`, lockfile and `verify.cjs`. ABS scans shared library (native watcher and two-minute scan), and compose prunes scan logs older than 14 days. Before any version upgrade, capture a consistent SQLite/config backup, verify restore using disposable copies, compare upstream package/lock and verify native SQLite/nusqlite on ARM64. ABS 3.x replaces the web client and legacy API tokens; existing integration uses API keys, but live compatibility must be tested. Preserve permissions, Cloudflare header transform, public access restrictions and data/library. Do not combine ABS or tunnel upgrades with converter deployment. Maintain regular verified backups (database plus metadata, and separate library backup as appropriate); do not invent a backup or claim it exists.

Do not delete files or old images without explicit permission and verified recovery. No secrets in GitHub, Workspace or logs.
