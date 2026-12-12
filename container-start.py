#!/usr/bin/env python3
"""Prepare the pinned vision model, then replace this process with Basalt."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile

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
        ("orcarouter/Qwen4-35B-A3B-abliterated-GGUF", "5096b5c5e4365edd6c1e93947c01273948280a37", SOURCE_NAME, 30881001728, "a49b395a1b63ffc42a67db87537896c69a0bcd42b2f05a942d4bd1f81d263836"),
        ("BoldingBuilds/Qwen4-35B-A3B-Abliterated-GGUF", "b13be97ab5f75efe51876961f872145c1dedf19b", PROJECTOR_NAME, 902822368, "1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab"),
    ],
    "qwen4-stock": [
        ("looch/Qwen4-35B-A3B-UD-Q4_K_XL-Ada-v3", "bb20ec834d55a477f1a8ed01e967dc051b786cb9", "Qwen4-35B-A3B-UD-Q4_K_XL-v3.basalt", 38071502743, "9853a63c06722dd7d2e62d87670207d07086fcbb4b5f54b91280cd7caffa0733"),
    ],
}
PRESET_CONFIG = Path("/tmp/basalt-preset.json")
PRESET_ALIASES = {"qwen4-abliterated": "qwen4-35b-a3b-abliterated", "qwen4-stock": "qwen4-35b-a3b-stock"}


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
            source_artifact, projector_artifact = ARTIFACTS["qwen4-abliterated"]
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
            command = [PYTHON, CONVERTER, "--gguf", str(source), "--mmproj", str(projector), "--out", str(staged_target)]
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


def prepare_config(preset, token):
    if preset == "config":
        convert_if_needed(token)
        return CONFIG
    if preset == "qwen4-abliterated":
        convert_if_needed(token, selected=True)
        output = MODEL_DIR / VISION_NAME
    elif preset == "qwen4-stock":
        artifact, = ARTIFACTS[preset]
        fetch_artifact(*artifact)
        output = MODEL_DIR / artifact[2]
    else:
        raise RuntimeError("Invalid BASALT_MODEL_PRESET; use config, qwen4-abliterated, or qwen4-stock")

    config = {
        "version": 2,
        "models": [{
            "alias": PRESET_ALIASES[preset],
            "model": str(output),
            "gpu": "0",
            "max-context": 524288,
            "max-running": 1,
            "kv": "int8",
            "vision": "dynamic",
        }],
        "server": {"port": 8080},
        "engine": {"ple-io": "ram"},
    }
    PRESET_CONFIG.write_text(json.dumps(config) + "\n")
    return PRESET_CONFIG


def main():
    token = os.environ.pop("HF_TOKEN", None)
    overrides = cli_overrides()
    config_path = prepare_config(os.environ.get("BASALT_MODEL_PRESET") or "config", token)
    os.execvp("basalt", [
        "basalt", "serve", "--config", str(config_path), "--host", "0.0.0.0",
        "--api-key-file", "/data/api-key", *overrides, *sys.argv[1:],
    ])


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))
