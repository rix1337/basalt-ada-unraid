# Basalt-Ada on Unraid

The Unraid template uses `ghcr.io/rix1337/basalt-ada-unraid:latest`. The image contains the verified Linux x64 release of [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) and updates after a successful smoke test.

## Install on Unraid

Install the new template. This block adds the config and API key only when they are missing. The default preset, `qwen4-abliterated`, downloads the prebuilt Swift-Qwen4-35B-A3B Uncensored Heretic Ada pack (about 52 GB, with vision, MTP and DFlash 2 inside).

```sh
appdata=/mnt/user/appdata/basalt
repo=https://raw.githubusercontent.com/rix1337/basalt-ada-unraid/main
templates=/boot/config/plugins/dockerMan/templates-user
mkdir -p "$appdata/models" "$templates"
if [ ! -e "$appdata/basalt_config.json" ]; then
  curl -fsSL "$repo/basalt_config.json" -o "$appdata/basalt_config.json"
fi
if [ ! -e "$appdata/api-key" ]; then
  (umask 077; set -C; openssl rand -hex 32 > "$appdata/api-key")
fi
curl -fsSL https://raw.githubusercontent.com/rix1337/docker-templates/refs/heads/main/rix1337/basalt-ada.xml -o "$templates/my-basalt-ada.xml"
```

Browse the [Basalt-Ada Unraid template source](https://github.com/rix1337/docker-templates/blob/main/rix1337/basalt-ada.xml).

The app icon comes from [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) and is licensed under [MIT](LICENSE.icon).

Run `nvidia-smi -L` to check that Unraid detects your GPU. Select **Docker → Add Container → Template → basalt-ada**. For the files staged above, the API key, and the new template, set only the GPU UUID in `NVIDIA_VISIBLE_DEVICES`, then start the container. Standard users can change the mode. Defaults are 512K context, int8 KV, dynamic vision, and a Docker memory limit of 48 GiB with no swap. The web UI and API use the selected Unraid host port, defaulting to `8080`.

The container places `billion-context` (`bili`) in front of the Basalt model API on port `8080` by default. Requests to `/v1/chat/completions`, `/v1/messages`, and `/v1/responses` are compressed with a 512K context window before reaching Basalt on the internal loopback port `8081`. The Basalt web UI, model list, health check, and other endpoints pass straight through. No OpenCode or T3 plugin is needed. Proxy sessions and logs are kept in `/mnt/user/appdata/basalt/billion-context`. Startup logs whether compression is on or off.

To turn it off, set `BASALT_BILLION_CONTEXT=off` (`0`, `false`, `no`, and `disabled` also work). Basalt then starts directly on port `8080` without the proxy. The default is `on`.

## Choose a model in Unraid

Select a value under **Basalt model preset**.

| Preset | Behavior |
| --- | --- |
| `qwen4-abliterated` | Default. Downloads the verified [Swift-Qwen4-35B-A3B Uncensored Heretic Ada pack](https://huggingface.co/loetmacht/Swift-Qwen4-35B-A3B-Uncensored-Heretic-Basalt-UD-Q5_K_XL-Q8PLE) (UD-Q5_K_XL). It keeps the vision tower, so images and video still work. The pack's 20 GiB Q8_0 n-gram table is locked in RAM (`ram`), so decode never reads it from the SSD; set **Basalt PLE I/O** to `direct` only if the container runs out of memory. The previous abliterated pack is deleted at startup once no model in `basalt_config.json` uses it. |
| `qwen4-convert` | Converts the OrcaRouter Mix-31G GGUF and BF16 projector into a vision-enabled `.basalt` pack. |
| `config` | Keeps the settings in `/mnt/user/appdata/basalt/basalt_config.json`. |
| `qwen4-stock` | Downloads the [ready-made Qwen4 UD-Q4_K_XL Ada pack with vision](https://huggingface.co/looch/Qwen4-35B-A3B-UD-Q4_K_XL-Ada-v3). It is about 38 GB and needs no token. |

With the Mix-31G GGUF and BF16 projector in `/mnt/user/appdata/basalt/models`, `qwen4-convert` needs no `HF_TOKEN`. To download a missing GGUF automatically, set `HF_TOKEN` to a Hugging Face read token with access to the model. Unraid masks the value, but Docker stores it in the container configuration. Remove it from the template after the download. A converted model loads directly on later starts. Downloaded source files remain in place.

Presets use 512K context, one concurrent request, and dynamic vision, so images keep working with every preset. **Basalt max context** and **Basalt vision** are dropdowns. Other fields are in the advanced view. Set an override to `config` or leave it empty to keep the value from the JSON config or selected preset.

| Variable | Setting |
| --- | --- |
| `BASALT_MAX_CONTEXT` | Context window in tokens, dropdown up to 1,048,576 |
| `BASALT_BILLION_CONTEXT` | `on` (default) enables billion-context compression in front of the API; `off` disables it |
| `BASALT_VISION` | Image input, such as `dynamic` or `off` |
| `BASALT_MAX_RUNNING` | Concurrent requests |
| `BASALT_KV` | KV cache format |
| `BASALT_KV_RESIDENT` | Number of KV cells resident in VRAM |
| `BASALT_PLE_IO` | Read the N-gram table from `ram` or directly from SSD with `direct` |

Overrides apply to every model entry. To use different values per model, select `config` and edit the JSON file. Basalt checks which values each model supports. Explicit CLI arguments take precedence.

Interrupted downloads resume on the next start. On failure, startup stops with an error in `docker logs basalt-ada`. The template does not set a Docker restart policy.

For automatic image updates, enable **Auto Update Applications** for `basalt-ada`. GitHub Actions checks every six hours for a new Ada fork release. Reload the current template to see new Unraid fields.

## Run Muse Glimmer 1.5 instead of Qwen4

`ghcr.io/rix1337/basalt-ada-unraid:glimmer` runs [Muse Glimmer 1.5 30B Uncensored IQ3_S with vision](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S-Basalt-RTX40) on [Basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40) v0.3.16, because Basalt-Ada cannot load this pack. It uses 512K context, NVFP4 KV and the DFlash 2 drafter, and downloads about 16 GB on the first start. It never removes other models.

Create a second container, `basalt-glimmer`, from the `basalt-ada` template with the same host port and paths. Set **Repository** to the `:glimmer` tag and **Basalt model preset** to `glimmer-uncensored`. The GPU holds one of the two at a time, so to switch, stop one container and start the other. The shared port prevents both from running together. The API key stays the same, and requests that still name the other preset's model go to the one that is running.

## Use prepared Basalt models

Engine-compatible `.basalt` packs load without conversion. Place the pack in `/mnt/user/appdata/basalt/models`, then set `models[0].model` in `/mnt/user/appdata/basalt/basalt_config.json` to `/models/FILENAME.basalt`. Use the context limit, KV format, and vision setting documented for that model. Keep `api-key` in place and restart the container. Packs depend on the engine and format. See the [Basalt-Ada model overview and pack links](https://github.com/KurrynDev13/Basalt-Ada#models). Automatic conversion supports only the bundled Mix-31G GGUF with its specified projector.

## Download model files manually

The bundled [OrcaRouter GGUF](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) requires repository access and a [Hugging Face read token](https://huggingface.co/settings/tokens). Enter the token at the hidden prompt in the Unraid terminal. If a download is interrupted, run the block again.

```bash
(
  set -euo pipefail
  models=/mnt/user/appdata/basalt/models
  mkdir -p "$models"
  model="$models/Qwen4-35B-A3B-abliterated-Mix-31G.gguf"
  projector="$models/mmproj-Qwen4-35B-A3B-BF16.gguf"

  if [[ ! -f "$model" || "$(stat -c %s "$model")" != 30881001728 ]]; then
    read -rsp 'Hugging Face read token: ' hf_token
    printf '\n'
    printf 'Authorization: Bearer %s\n' "$hf_token" |
      curl -fL --retry 3 -C - -H @- -o "$model.part" \
        'https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF/resolve/5096b5c5e4365edd6c1e93947c01273948280a37/Qwen4-35B-A3B-abliterated-Mix-31G.gguf'
    unset hf_token
    test "$(stat -c %s "$model.part")" = 30881001728
    mv "$model.part" "$model"
  fi

  projector_sha=1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab
  if ! printf '%s  %s\n' "$projector_sha" "$projector" | sha256sum --status -c -; then
    curl -fL --retry 3 -C - -o "$projector.part" \
      'https://huggingface.co/BoldingBuilds/Qwen4-35B-A3B-Abliterated-GGUF/resolve/b13be97ab5f75efe51876961f872145c1dedf19b/mmproj-Qwen4-35B-A3B-BF16.gguf'
    printf '%s  %s\n' "$projector_sha" "$projector.part" | sha256sum -c -
    mv "$projector.part" "$projector"
  fi
)
```

For manual conversion, run `bash convert-model.sh`. Allow about 64 GB on an SSD pool for the downloads and converted model.
