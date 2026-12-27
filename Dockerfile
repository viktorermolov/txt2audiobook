# syntax=docker/dockerfile:1.6
# Pinned by digest (3.11.17, 2026-10-06): a bare tag silently reused a months-old
# cached base. Bump deliberately: docker buildx imagetools inspect <tag>.
FROM python:3.11-slim-bookworm@sha256:0a310eeecf4e1f5a0743f9a6520c90c88d089c903ca5fd283f501e3a805f5f89

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TZ=Europe/Moscow \
    LANG=ru_RU.UTF-8 \
    LC_ALL=C.UTF-8 \
    OMP_NUM_THREADS=3 \
    ORT_DISABLE_TELEMETRY=1

# upgrade picks up Debian security fixes released after the pinned base.
RUN export DEBIAN_FRONTEND=noninteractive \
    && apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
        ffmpeg git \
        ca-certificates \
        curl \
        tzdata \
        locales \
        libgomp1 \
    && sed -i 's/^# *\(ru_RU.UTF-8\)/\1/' /etc/locale.gen \
    && locale-gen \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
# Exact upstream commit, not a moving tag. BuildKit verifies every downloaded file.
ADD --checksum=sha256:1e73d4f4dccfb371c6f0569b7c73407d250c1a2034daef4a1b85862a68a19acd https://huggingface.co/region23/tiny-vanya/resolve/4c2bd5ccae1fd397c192d4bcb2d9962a2c6acc20/code/tiny_vanya-0.4.14-py3-none-any.whl /tmp/tiny_vanya-0.4.14-py3-none-any.whl
ADD --checksum=sha256:91c131aef9ea12692d0159130102e3f4be7903c83f5d8403faf20fee924af1f7 https://huggingface.co/region23/tiny-vanya/resolve/4c2bd5ccae1fd397c192d4bcb2d9962a2c6acc20/onnx/m1.onnx /opt/tiny-vanya/onnx/m1.onnx
ADD --checksum=sha256:207c6fda01ca01edd05cda434178994d8c9d5801816ad0feb36832089979da56 https://huggingface.co/region23/tiny-vanya/resolve/4c2bd5ccae1fd397c192d4bcb2d9962a2c6acc20/onnx/m1.json /opt/tiny-vanya/onnx/m1.json
ADD --checksum=sha256:a18f51254af1ee68d73e4294764b6d4f819de4d5079a2d3beb517fd85be01dc6 https://huggingface.co/region23/tiny-vanya/resolve/4c2bd5ccae1fd397c192d4bcb2d9962a2c6acc20/onnx/f1.onnx /opt/tiny-vanya/onnx/f1.onnx
ADD --checksum=sha256:8c9d12916a86f21d6bc6b80b374946bf3542b1cd02f583adff68df86dfd25e22 https://huggingface.co/region23/tiny-vanya/resolve/4c2bd5ccae1fd397c192d4bcb2d9962a2c6acc20/onnx/f1.json /opt/tiny-vanya/onnx/f1.json
ADD --checksum=sha256:cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30 https://huggingface.co/region23/tiny-vanya/resolve/4c2bd5ccae1fd397c192d4bcb2d9962a2c6acc20/LICENSE /opt/tiny-vanya/LICENSE
ADD --checksum=sha256:e136a6af001dd43a9002f20f39dd56d200afa9a6d408e28a625d90c9a0c22143 https://huggingface.co/region23/tiny-vanya/resolve/4c2bd5ccae1fd397c192d4bcb2d9962a2c6acc20/LICENSE-Dialogs-OpenRAIL.md /opt/tiny-vanya/LICENSE-Dialogs-OpenRAIL.md
ADD --checksum=sha256:d3bab51d4b1f34b13a80520ce2541828a6d3550aa45c94642bbd0396904057c2 https://huggingface.co/region23/tiny-vanya/resolve/4c2bd5ccae1fd397c192d4bcb2d9962a2c6acc20/NOTICE /opt/tiny-vanya/NOTICE
# The base image ships pip/setuptools/wheel with known advisories.
RUN pip install --no-cache-dir --upgrade pip==26.2.1 setuptools==84.0.0 wheel==0.48.0 \
    && pip install --no-cache-dir -r /app/requirements.txt /tmp/tiny_vanya-0.4.14-py3-none-any.whl \
    && pip check \
    && rm /tmp/tiny_vanya-0.4.14-py3-none-any.whl \
    && chmod 0444 /opt/tiny-vanya/onnx/* /opt/tiny-vanya/LICENSE* /opt/tiny-vanya/NOTICE \
    && apt-get purge -y git && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

ARG VERSION=dev
LABEL org.opencontainers.image.source="https://github.com/viktorermolov/txt2audiobook" \
      org.opencontainers.image.version="$VERSION"
COPY app /app/app
COPY scripts /app/scripts

RUN mkdir -p /data/books /data/audiobook /data/state /data/work /data/voices /data/config

# No VOLUME: compose bind-mounts every path explicitly. A declared VOLUME made
# Compose carry an old read-write bind of the whole data/config directory into
# every recreated container, defeating the single read-only config.yaml mount.

ENV AUDIOBOOK_CONFIG=/data/config/config.yaml

CMD ["python", "-m", "app"]
