#!/usr/bin/env python3
"""Prepare the pinned vision model, then run Basalt behind billion-context."""

import fcntl
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from urllib.parse import urlsplit

CONFIG = Path("/data/basalt_config.json")
MODEL_DIR = Path("/models")
VISION_NAME = "Qwen4-35B-A3B-abliterated-Mix-31G-vision.basalt"
SOURCE_NAME = "Qwen4-35B-A3B-abliterated-Mix-31G.gguf"
PROJECTOR_NAME = "mmproj-Qwen4-35B-A3B-BF16.gguf"
CONVERTER = "/opt/basalt/tools/convert/convert.py"
PYTHON = "/opt/basalt/.venv/bin/python"
LOCK = MODEL_DIR / f".{VISION_NAME}.lock"
STAGING_PREFIX = f".{VISION_NAME}.staging-"
ARTIFACTS = {
    "qwen4-abliterated": [
        ("loetmacht/Swift-Qwen4-35B-A3B-Uncensored-Heretic-Basalt-UD-Q5_K_XL-Q8PLE", "15913822e5e8f3eae3b9cfb279d113eff398b53f", "Swift-Qwen4-35B-heretic-UD-Q5_K_XL-Q8PLE.basalt", 51870793063, "2e1fea78b00b2c793705fff945a1fdaff60e1aa6fb358b5f34079febd49c052d"),
    ],
    "qwen4-convert": [
        ("orcarouter/Qwen4-35B-A3B-abliterated-GGUF", "5096b5c5e4365edd6c1e93947c01273948280a37", SOURCE_NAME, 30881001728, "a49b395a1b63ffc42a67db87537896c69a0bcd42b2f05a942d4bd1f81d263836"),
        ("BoldingBuilds/Qwen4-35B-A3B-Abliterated-GGUF", "b13be97ab5f75efe51876961f872145c1dedf19b", PROJECTOR_NAME, 902822368, "1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab"),
    ],
    "glimmer-uncensored": [
        ("FahadAlAlawi/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S-Basalt-RTX40", "133f08b2b0edec7a13ed613a410a8a323b194246", "Muse-Glimmer-1.5-30B-Uncensored-IQ3_S-Vision-Basalt-RTX40.basalt", 16145123414, "a5977bcab173828f79a9c85d28ff7880164e1c8a9785e508ef0f17c69063c076"),
    ],
    "qwen4-stock": [
        ("looch/Qwen4-35B-A3B-UD-Q4_K_XL-Ada-v3", "bb20ec834d55a477f1a8ed01e967dc051b786cb9", "Qwen4-35B-A3B-UD-Q4_K_XL-v3.basalt", 38071502743, "9853a63c06722dd7d2e62d87670207d07086fcbb4b5f54b91280cd7caffa0733"),
    ],
}
PRESET_CONFIG = Path("/tmp/basalt-preset.json")
PRESET_ALIASES = {"qwen4-abliterated": "swift-qwen4-35b-a3b-abliterated", "qwen4-stock": "qwen4-35b-a3b-stock",
                  "qwen4-convert": "qwen4-35b-a3b-abliterated", "glimmer-uncensored": "muse-glimmer-1.5-30b-uncensored"}
# The Basalt-RTX40 image runs only this preset: Basalt-Ada cannot load its GGUF layout, and the Qwen presets
# may delete replaced packs from the shared models directory.
GLIMMER_PRESET = "glimmer-uncensored"
# Alias the abliterated pack had before it became Swift; a config still naming it is renamed at startup.
RENAMED_ALIASES = {"qwen4-35b-a3b-abliterated": PRESET_ALIASES["qwen4-abliterated"]}
# Every preset locks the n-gram table in RAM: reading its rows from the SSD would hammer the disk on every token.
PRESET_PLE_IO = {"qwen4-abliterated": "ram", "qwen4-stock": "ram", "qwen4-convert": "ram"}
# Packs the qwen4-abliterated preset replaced; removed only when the new pack needs their disk space.
REPLACED_PACKS = ("Qwen4-35B-A3B-abliterated-UD-Q4_K_XL.basalt",)
DEFAULT_MAX_CONTEXT = 524288
GATEWAY_HOST = "0.0.0.0"
GATEWAY_PORT = 8080
BASALT_HOST = "127.0.0.1"
BASALT_PORT = 8081
BILI_HOST = "127.0.0.1"
BILI_PORT = 8787
BILI_ENABLED_ENV = "BASALT_BILLION_CONTEXT"
BILI_DATA = Path("/data/billion-context")
BILI_CONFIG = Path("/tmp/basalt-billion-context.json")
MODEL_PATHS = frozenset((
    "/v1/chat/completions", "/chat/completions",
    "/v1/messages", "/messages", "/v1/v1/messages",
    "/v1/responses", "/responses",
))
HOP_BY_HOP = frozenset((
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection",
    "te", "trailer", "transfer-encoding", "upgrade",
))
MAX_REQUEST_BYTES = 256 * 1024 * 1024


class RequestTooLarge(Exception):
    pass


def connection_tokens(values):
    tokens = set()
    for value in values:
        tokens.update(part.strip().lower() for part in value.split(",") if part.strip())
    return tokens


def is_loopback(address):
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


# Aliases of the running config, set by main().
SERVED_ALIASES = []


def redirect_model(body):
    """Let a client that still names another preset's model use the one that is running, so that switching
    containers needs no client change. Any other unknown name keeps Basalt's own 404."""
    if not body or len(SERVED_ALIASES) != 1:
        return body
    try:
        request = json.loads(body)
    except ValueError:
        return body
    if not isinstance(request, dict) or not isinstance(request.get("model"), str):
        return body
    known = {*PRESET_ALIASES.values(), *RENAMED_ALIASES}
    if request["model"] in SERVED_ALIASES or request["model"] not in known:
        return body
    request["model"] = SERVED_ALIASES[0]
    return json.dumps(request).encode()


def read_chunk(stream):
    read1 = getattr(stream, "read1", None)
    return read1(65536) if read1 is not None else stream.read(1)


def billion_context_enabled(environment=None):
    environment = os.environ if environment is None else environment
    value = environment.get(BILI_ENABLED_ENV, "on").strip().lower()
    if value in ("", "1", "on", "true", "yes", "enabled"):
        return True
    if value in ("0", "off", "false", "no", "disabled"):
        return False
    raise RuntimeError(f"Invalid {BILI_ENABLED_ENV}={value!r}; use on or off")


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "BasaltGateway"

    def log_message(self, format, *args):
        pass

    def _read_body(self):
        encoding = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in encoding:
            chunks = []
            total = 0
            while True:
                line = self.rfile.readline(65536)
                if not line:
                    raise ValueError("truncated chunked request")
                size = int(line.split(b";", 1)[0].strip() or b"0", 16)
                if size == 0:
                    while True:
                        trailer = self.rfile.readline(65536)
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                total += size
                if total > MAX_REQUEST_BYTES:
                    raise RequestTooLarge(f"request body exceeds {MAX_REQUEST_BYTES} bytes")
                data = self.rfile.read(size)
                if len(data) != size:
                    raise ValueError("truncated chunked request body")
                chunks.append(data)
                self.rfile.read(2)
            return b"".join(chunks)
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return None
        length = int(raw_length)
        if length < 0:
            raise ValueError("invalid Content-Length")
        if length > MAX_REQUEST_BYTES:
            raise RequestTooLarge(f"request body exceeds {MAX_REQUEST_BYTES} bytes")
        data = self.rfile.read(length)
        if len(data) != length:
            raise ValueError("truncated request body")
        return data

    def _json_error(self, status, message):
        body = json.dumps({"error": {"message": f"Basalt gateway: {message}", "type": "proxy_error"}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self._response_started = True
        self.close_connection = True
        if self.command != "HEAD":
            self.wfile.write(body)

    def _relay_response(self, response):
        status = response.status
        headers = response.getheaders()
        tokens = connection_tokens([value for key, value in headers if key.lower() == "connection"])
        length = response.getheader("Content-Length")
        bodyless = status in (204, 304) or 100 <= status < 200
        no_body = self.command == "HEAD" or bodyless
        chunked = not no_body and length is None
        self.send_response_only(status, response.reason)
        for key, value in headers:
            lower = key.lower()
            if lower in HOP_BY_HOP or lower in tokens or lower == "content-length":
                continue
            self.send_header(key, value)
        if length is not None and not bodyless:
            self.send_header("Content-Length", length)
        elif chunked:
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self._response_started = True
        if no_body:
            return
        if chunked:
            while True:
                data = read_chunk(response)
                if not data:
                    break
                self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        else:
            while True:
                data = read_chunk(response)
                if not data:
                    break
                self.wfile.write(data)
                self.wfile.flush()

    def _forward(self):
        url = urlsplit(self.path)
        path = url.path or "/"
        target_path = path + (("?" + url.query) if url.query else "")
        target_port = BILI_PORT if self.command == "POST" and path in MODEL_PATHS else BASALT_PORT
        encoding = (self.headers.get("Transfer-Encoding") or "").lower()
        has_body = self.headers.get("Content-Length") is not None or "chunked" in encoding
        body = self._read_body() if has_body else None
        if self.command == "POST":
            body = redirect_model(body)
        tokens = connection_tokens(self.headers.get_all("Connection") or [])
        outgoing = []
        for key, value in self.headers.items():
            lower = key.lower()
            if lower in HOP_BY_HOP or lower in tokens or lower in ("content-length", "expect"):
                continue
            outgoing.append((key, value))
        if not any(key.lower() == "host" for key, _ in outgoing):
            outgoing.append(("Host", self.headers.get("Host") or f"{BASALT_HOST}:{target_port}"))
        client = self.client_address[0]
        if not is_loopback(client):
            existing = next((value for key, value in outgoing if key.lower() == "x-forwarded-for"), "")
            outgoing = [(key, value) for key, value in outgoing if key.lower() != "x-forwarded-for"]
            outgoing.append(("X-Forwarded-For", f"{existing}, {client}" if existing else client))
        if body is not None:
            outgoing.append(("Content-Length", str(len(body))))
        upstream = http.client.HTTPConnection("127.0.0.1", target_port, timeout=None)
        try:
            upstream.putrequest(self.command, target_path, skip_host=True, skip_accept_encoding=True)
            for key, value in outgoing:
                upstream.putheader(key, value)
            upstream.putheader("Connection", "close")
            upstream.endheaders()
            if body:
                upstream.send(body)
            self._relay_response(upstream.getresponse())
        finally:
            upstream.close()

    def _proxy(self):
        self._response_started = False
        try:
            self._forward()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except RequestTooLarge as error:
            if not self._response_started:
                self._json_error(413, str(error))
            else:
                self.close_connection = True
        except Exception as error:
            if not self._response_started:
                self._json_error(502, str(error))
            else:
                self.close_connection = True
            print(f"[gateway] {self.command} {self.path}: {error}", file=sys.stderr, flush=True)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _proxy


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


def flag_value(words, flag):
    for index, word in enumerate(words):
        if word == flag and index + 1 < len(words):
            return words[index + 1]
    return None


def configured_model_limits(config_path):
    try:
        config = json.loads(Path(config_path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read Basalt config {config_path}: {error}") from error
    models, limits = {}, []
    for entry in config.get("models", []):
        if not isinstance(entry, dict):
            continue
        alias = entry.get("alias")
        value = entry.get("max-context")
        limit = value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None
        if isinstance(alias, str) and alias.strip():
            models[alias.strip()] = limit
        if limit is not None:
            limits.append(limit)
    return models, limits


def write_bili_config(config_path, overrides):
    models, limits = configured_model_limits(config_path)
    override = flag_value(overrides, "--max-context")
    context = int(override) if override else (min(limits) if limits else DEFAULT_MAX_CONTEXT)
    if override:
        models = {alias: context for alias in models}
    BILI_DATA.mkdir(parents=True, exist_ok=True)
    upstream = f"http://{BASALT_HOST}:{BASALT_PORT}"
    declared = {}
    for alias, limit in models.items():
        model_context = limit or context
        declared[alias] = {"context": model_context, "output": min(8192, model_context)}
    config = {
        "port": BILI_PORT,
        "host": BILI_HOST,
        "upstream": upstream,
        "providers": {upstream: {"models": declared}} if declared else {},
        "compress": {"modelContextLimit": context},
        "autoUpdate": False,
        "advisoryCheck": False,
        "logFile": str(BILI_DATA / "bili.log"),
        "sessions": {"dir": str(BILI_DATA / "sessions")},
    }
    BILI_CONFIG.write_text(json.dumps(config, indent=2) + "\n")
    return context


def start_bili():
    binary = shutil.which("bili")
    if not binary:
        raise RuntimeError("billion-context is not installed: bili not found in PATH")
    environment = os.environ.copy()
    environment.update({
        "ACP_AUTO_UPDATE": "0",
        "BILI_CONFIG_FILE": str(BILI_CONFIG),
        "XDG_CONFIG_HOME": str(BILI_DATA / "config"),
        "XDG_DATA_HOME": str(BILI_DATA / "data"),
        "XDG_STATE_HOME": str(BILI_DATA / "state"),
        "XDG_CACHE_HOME": str(BILI_DATA / "cache"),
    })
    print(f"[bili] starting billion-context proxy on {BILI_HOST}:{BILI_PORT}", flush=True)
    return subprocess.Popen(
        [binary, "start", "--config", str(BILI_CONFIG), "--port", str(BILI_PORT), "--host", BILI_HOST],
        env=environment,
    )


def wait_bili_health(process, stop=None, timeout=30.0):
    deadline = time.monotonic() + timeout
    url = f"http://{BILI_HOST}:{BILI_PORT}/__bili/health"
    while time.monotonic() < deadline:
        if stop is not None and stop.is_set():
            return False
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"billion-context proxy exited during startup with status {code}")
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                if response.status == 200:
                    return True
        except OSError:
            pass
        if stop is not None:
            if stop.wait(0.2):
                return False
        else:
            time.sleep(0.2)
    raise RuntimeError("billion-context proxy did not become healthy")


# Replace the shell with Basalt so signals and exit status still go to the server.
# Keep the streams separate and drop only this CPU capability notice.
BASALT_LOG_FILTER = """\
notice=$1
shift
exec "$@" > >(grep --line-buffered -Fvx -- "$notice") \
          2> >(grep --line-buffered -Fvx -- "$notice" >&2)
"""
AVX512_NOTICE = (
    "[server] warning: this CPU has no AVX-512: the expert kernels run on AVX-2 "
    "(multi-token for the i-quant gate/up rows)"
)


def basalt_command(config_path, host, overrides):
    return [
        "/bin/bash", "-c", BASALT_LOG_FILTER, "basalt-filter", AVX512_NOTICE,
        "basalt", "serve", "--config", str(config_path), "--host", host,
        "--api-key-file", "/data/api-key", *overrides, *sys.argv[1:],
    ]


def start_basalt(config_path, overrides):
    print(f"[server] starting Basalt on {BASALT_HOST}:{BASALT_PORT}", flush=True)
    return subprocess.Popen(basalt_command(config_path, BASALT_HOST, ["--port", str(BASALT_PORT), *overrides]))


def cli_overrides(environment=None):
    environment = os.environ if environment is None else environment
    specs = {
        "BASALT_MAX_CONTEXT": ("--max-context", lambda value: re.fullmatch(r"[0-9]+", value) and int(value) > 0),
        "BASALT_MAX_RUNNING": ("--max-running", lambda value: re.fullmatch(r"[0-9]+", value) and 1 <= int(value) <= 64),
        "BASALT_KV": ("--kv", lambda value: value in {"fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5", "fp8"}),
        "BASALT_VISION": ("--vision", lambda value: value in {"off", "dynamic", "cpu"} or bool(re.fullmatch(r"[0-9]+", value))),
        "BASALT_KV_RESIDENT": ("--kv-resident", lambda value: bool(re.fullmatch(r"[0-9]+", value))),
        "BASALT_PLE_IO": ("--ple-io", lambda value: value in {"direct", "ram"}),
    }
    result = []
    for name, (flag, valid) in specs.items():
        value = environment.get(name, "")
        if not value or value == "config":
            continue
        try:
            ok = valid(value)
        except ValueError:
            ok = False
        if not ok:
            raise RuntimeError(f"Invalid {name}={value!r}; see container documentation for allowed values")
        result.extend((flag, value))
    return result


def configured_models():
    try:
        config = json.loads(CONFIG.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read Basalt config {CONFIG}: {error}") from error
    models = config.get("models", [])
    if not isinstance(models, list):
        raise RuntimeError(f"Basalt config {CONFIG} has invalid 'models' list")
    return [entry.get("model") for entry in models if isinstance(entry, dict)]


def clean_staging():
    for path in MODEL_DIR.glob(f"{STAGING_PREFIX}*"):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def convert_if_needed(token, *, selected=False):
    target = MODEL_DIR / VISION_NAME
    if target.is_file() or (not selected and str(target) not in configured_models()):
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        clean_staging()
        if target.is_file():
            return

        if selected or token:
            source_artifact, projector_artifact = ARTIFACTS["qwen4-convert"]
            fetch_artifact(*source_artifact, token=token, gated=True)
            fetch_artifact(*projector_artifact)

        source = MODEL_DIR / SOURCE_NAME
        projector = MODEL_DIR / PROJECTOR_NAME
        for path, description in ((source, "source model"), (projector, "pinned vision projector")):
            if not path.is_file():
                raise RuntimeError(f"Missing {description}: {path}")

        staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=MODEL_DIR))
        staged_target = staging / VISION_NAME
        child = None
        previous_handler = signal.getsignal(signal.SIGTERM)

        def terminate(signum, _frame):
            if child is not None and child.poll() is None:
                child.terminate()

        signal.signal(signal.SIGTERM, terminate)
        try:
            command = [PYTHON, CONVERTER, "--gguf", str(source), "--mmproj", str(projector), "--compat-bf16", "--out", str(staged_target)]
            child = subprocess.Popen(command)
            status = child.wait()
            if status:
                raise RuntimeError(f"Basalt model conversion failed with exit status {status}")
            if not staged_target.is_file():
                raise RuntimeError(f"Basalt conversion did not create {staged_target}")
            os.replace(staged_target, target)
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
            shutil.rmtree(staging, ignore_errors=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_artifact(repo, revision, filename, size, checksum, *, token=None, gated=False):
    target = MODEL_DIR / filename
    if target.is_file():
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with (MODEL_DIR / f".{filename}.lock").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if target.is_file():
            return

        if part.is_file() and part.stat().st_size >= size:
            if part.stat().st_size == size and sha256(part) == checksum:
                os.replace(part, target)
                return
            part.unlink()

        if gated and not token:
            raise RuntimeError(f"Missing {filename}; set HF_TOKEN or place the GGUF in {MODEL_DIR}")
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        command = ["curl", "-fLsS", "--retry", "3", "--connect-timeout", "20",
                   "--speed-time", "90", "--speed-limit", "1024", "-C", "-", "-o", str(part)]
        header = None
        if gated:
            if not re.fullmatch(r"hf_[A-Za-z0-9]+", token):
                raise RuntimeError("HF_TOKEN must be a Hugging Face read token")
            command += ["-H", "@-"]
            header = f"Authorization: Bearer {token}\n"
        print(f"Downloading {filename} from Hugging Face", flush=True)
        try:
            subprocess.run([*command, url], input=header, text=True, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Download failed for {filename} (curl exit {error.returncode})") from error

        if not part.is_file() or part.stat().st_size != size or sha256(part) != checksum:
            if part.is_file() and part.stat().st_size >= size:
                part.unlink()
            raise RuntimeError(f"Download failed size or SHA-256 verification for {filename}")
        os.replace(part, target)


def write_config(config):
    backup = CONFIG.with_name(CONFIG.name + ".bak")
    if not backup.exists():
        shutil.copy2(CONFIG, backup)
    staged = CONFIG.with_name(CONFIG.name + ".tmp")
    staged.write_text(json.dumps(config, indent=2) + "\n")
    os.replace(staged, CONFIG)


def migrate_replaced_packs():
    """Point a hand-written basalt_config.json at the pack that replaced the abliterated one it names."""
    try:
        config = json.loads(CONFIG.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    artifact, = ARTIFACTS["qwen4-abliterated"]
    replacement = str(MODEL_DIR / artifact[2])
    entries = [entry for entry in config.get("models", []) if isinstance(entry, dict)]
    changed = False
    if any(isinstance(entry.get("model"), str) and Path(entry["model"]).name in REPLACED_PACKS for entry in entries):
        make_room(artifact[3])
        fetch_artifact(*artifact)
        for entry in entries:
            model = entry.get("model")
            if isinstance(model, str) and Path(model).name in REPLACED_PACKS:
                print(f"[server] {CONFIG.name}: {Path(model).name} was replaced by the Swift-Qwen4 pack", flush=True)
                entry["model"] = replacement
                changed = True
    for entry in entries:
        alias = entry.get("alias")
        if alias in RENAMED_ALIASES:
            entry["alias"] = RENAMED_ALIASES[alias]
            print(f"[server] {CONFIG.name}: model renamed {alias} -> {entry['alias']}", flush=True)
            changed = True
    if changed:
        write_config(config)
    return changed


def prepare_glimmer():
    """Configure Muse Glimmer without touching any other pack in the models directory."""
    artifact, = ARTIFACTS[GLIMMER_PRESET]
    target = MODEL_DIR / artifact[2]
    if not target.is_file():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        missing = artifact[3] - (part.stat().st_size if part.is_file() else 0)
        free = shutil.disk_usage(MODEL_DIR).free
        if free < missing + 2 * 1024 ** 3:
            raise RuntimeError(f"Not enough space in {MODEL_DIR} for {target.name}: {free / (1 << 30):.1f} GiB free, "
                               f"{missing / (1 << 30) + 2:.1f} GiB needed; no files were removed")
        fetch_artifact(*artifact)
    PRESET_CONFIG.write_text(json.dumps({
        "version": 2,
        "models": [{
            "alias": PRESET_ALIASES[GLIMMER_PRESET],
            "model": str(target),
            "gpu": "0",
            "max-context": DEFAULT_MAX_CONTEXT,
            "max-running": 1,
            "kv": "nvfp4",
            "spec": 8,
            "vision": "dynamic",
        }],
        "server": {"port": 8080},
    }) + "\n")
    return PRESET_CONFIG


def prepare_config(preset, token):
    glimmer_image = os.environ.get("BASALT_DEFAULT_PRESET") == GLIMMER_PRESET
    if glimmer_image != (preset == GLIMMER_PRESET):
        raise RuntimeError(f"BASALT_MODEL_PRESET={preset} does not match this image; {GLIMMER_PRESET} needs the "
                           ":glimmer image, every other preset needs :latest")
    if preset == GLIMMER_PRESET:
        return prepare_glimmer()
    if preset == "config":
        migrate_replaced_packs()
        convert_if_needed(token)
        remove_replaced_packs(configured_models())
        return CONFIG
    if preset == "qwen4-convert":
        convert_if_needed(token, selected=True)
        output = MODEL_DIR / VISION_NAME
    elif preset in ("qwen4-abliterated", "qwen4-stock"):
        artifact, = ARTIFACTS[preset]
        make_room(artifact[3])
        fetch_artifact(*artifact)
        output = MODEL_DIR / artifact[2]
    else:
        raise RuntimeError("Invalid BASALT_MODEL_PRESET; use config, qwen4-abliterated, qwen4-convert, or qwen4-stock")

    config = {
        "version": 2,
        "models": [{
            "alias": PRESET_ALIASES[preset],
            "model": str(output),
            "gpu": "0",
            "max-context": DEFAULT_MAX_CONTEXT,
            "max-running": 1,
            "kv": "int8",
            "vision": "dynamic",
        }],
        "server": {"port": 8080},
        "engine": {"ple-io": PRESET_PLE_IO[preset]},
    }
    PRESET_CONFIG.write_text(json.dumps(config) + "\n")
    remove_replaced_packs([output])
    return PRESET_CONFIG


def remove_replaced_packs(active_models):
    """Delete the abliterated packs an earlier preset downloaded once no configured model uses them."""
    names = {Path(str(model)).name for model in active_models if model}
    for name in REPLACED_PACKS:
        if name in names:
            continue
        path = MODEL_DIR / name
        if path.is_file():
            print(f"[server] removing old pack {name} ({path.stat().st_size / (1 << 30):.2f} GiB)", flush=True)
            path.unlink()


def make_room(size, keep=2 * 1024 ** 3):
    """Delete a replaced pack that is still configured when the models volume cannot hold the new download."""
    if not MODEL_DIR.is_dir():
        return
    for name in REPLACED_PACKS:
        if shutil.disk_usage(MODEL_DIR).free >= size + keep:
            return
        path = MODEL_DIR / name
        if path.is_file():
            print(f"[server] removing replaced pack {name} to make room for the new model", flush=True)
            path.unlink()


def log_models():
    for path in sorted(MODEL_DIR.iterdir()) if MODEL_DIR.is_dir() else ():
        if path.is_file() and path.suffix in (".basalt", ".gguf"):
            print(f"[server] models: {path.name} {path.stat().st_size / (1 << 30):.2f} GiB", flush=True)


def main():
    token = os.environ.pop("HF_TOKEN", None)
    overrides = cli_overrides()
    config_path = prepare_config(os.environ.get("BASALT_MODEL_PRESET") or os.environ.get("BASALT_DEFAULT_PRESET") or "qwen4-abliterated", token)
    log_models()
    if not billion_context_enabled():
        print(
            f"[server] billion-context compression is OFF ({BILI_ENABLED_ENV}={os.environ.get(BILI_ENABLED_ENV)!r}); "
            f"starting Basalt directly on {GATEWAY_HOST}:{GATEWAY_PORT}",
            flush=True,
        )
        command = basalt_command(config_path, GATEWAY_HOST, overrides)
        os.execv(command[0], command)
    context = write_bili_config(config_path, overrides)
    SERVED_ALIASES[:] = configured_model_limits(config_path)[0]
    print(
        f"[server] billion-context compression is ON by default (set {BILI_ENABLED_ENV}=off to disable); "
        f"context limit {context}, gateway {GATEWAY_HOST}:{GATEWAY_PORT} -> Basalt {BASALT_HOST}:{BASALT_PORT}",
        flush=True,
    )

    stop = threading.Event()
    previous_handlers = {}

    def request_stop(signum, _frame):
        stop.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signum] = signal.signal(signum, request_stop)

    bili = basalt = gateway = None
    try:
        bili = start_bili()
        if not wait_bili_health(bili, stop):
            return 0
        basalt = start_basalt(config_path, overrides)
        gateway = GatewayServer((GATEWAY_HOST, GATEWAY_PORT), GatewayHandler)
        threading.Thread(target=gateway.serve_forever, name="basalt-gateway", daemon=True).start()
        print(f"[server] gateway listening on {GATEWAY_HOST}:{GATEWAY_PORT}", flush=True)
        while not stop.wait(0.25):
            if bili.poll() is not None:
                raise RuntimeError(f"billion-context proxy exited with status {bili.returncode}")
            if basalt.poll() is not None:
                code = basalt.returncode
                return code if code >= 0 else 128 - code
    finally:
        if gateway is not None:
            try:
                gateway.shutdown()
            except Exception:
                pass
            gateway.server_close()
        for child in (bili, basalt):
            if child is not None and child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 10
        for child in (bili, basalt):
            if child is None:
                continue
            try:
                child.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))
