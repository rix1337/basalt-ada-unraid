ARG CUDA_TAG=13.0.2
ARG BILI_VERSION=0.1.219

FROM node:24-slim AS bili
ARG BILI_VERSION
RUN npm install -g --no-audit --no-fund "billion-context@${BILI_VERSION}"

FROM nvidia/cuda:${CUDA_TAG}-runtime-ubuntu24.04

# Default engine: Basalt-Ada (Qwen4). The :glimmer image passes Basalt-RTX40 and the glimmer-uncensored preset instead.
ARG BASALT_REPO=KurrynDev13/Basalt-Ada
ARG BASALT_VERSION=v0.7.2-ada.6
ARG BASALT_ARCHIVE=basalt-${BASALT_VERSION}-linux-x64.tar.gz
ARG BASALT_DEFAULT_PRESET=qwen4-abliterated
ARG BASALT_SHA256=7558d62f887876c299bfff3ea98df0d847759f9c4cbbae38d272c9f3e5705980

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl python3.12 python3.12-venv libavcodec60 libavformat60 libavutil58 libswscale7 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=bili /usr/local/bin/node /usr/local/bin/node
COPY --from=bili /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -sf ../lib/node_modules/billion-context/dist/index.js /usr/local/bin/bili \
 && node --version && bili --version

WORKDIR /opt/basalt
RUN set -eux; \
    archive="${BASALT_ARCHIVE}"; \
    curl -fsSL "https://github.com/${BASALT_REPO}/releases/download/${BASALT_VERSION}/${archive}" -o "/tmp/${archive}"; \
    echo "${BASALT_SHA256}  /tmp/${archive}" | sha256sum -c -; \
    tar -xzf "/tmp/${archive}" --strip-components=1 -C /opt/basalt; \
    curl -fsSL "https://codeload.github.com/${BASALT_REPO}/tar.gz/refs/tags/${BASALT_VERSION}" -o /tmp/source.tar.gz; \
    tar -xzf /tmp/source.tar.gz --wildcards --strip-components=1 -C /opt/basalt '*/tools/*'; \
    rm "/tmp/${archive}" /tmp/source.tar.gz; \
    python3.12 -m venv /opt/basalt/.venv; \
    if [ -f /opt/basalt/requirements.txt ]; then \
      /opt/basalt/.venv/bin/pip install --no-cache-dir -r /opt/basalt/requirements.txt; \
    else \
      /opt/basalt/.venv/bin/python -c "import tomllib; d=tomllib.load(open('/opt/basalt/pyproject.toml','rb')); open('/tmp/requirements.txt','w').write('\\n'.join(d['project']['dependencies'])+'\\n')"; \
      /opt/basalt/.venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt; \
    fi; \
    chmod +x /opt/basalt/bin/basalt

ENV HOME=/data PYTHONUNBUFFERED=1 BASALT_DEFAULT_PRESET=${BASALT_DEFAULT_PRESET} PATH=/opt/basalt/bin:$PATH
EXPOSE 8080
COPY container-start.py /opt/basalt/container-start.py
ENTRYPOINT ["/opt/basalt/.venv/bin/python", "/opt/basalt/container-start.py"]
