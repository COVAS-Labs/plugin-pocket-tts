# COVAS:NEXT Plugin Pocket TTS

Run zero-shot TTS locally using PocketTTS via a bundled `onnxruntime` backend.

## About

This plugin provides offline Text-to-Speech (TTS) for COVAS:NEXT using **PocketTTS** through a bundled **ONNX Runtime** backend. PocketTTS clones a voice from a short reference clip, so you can keep synthesis local while swapping voices just by changing the reference audio.

## Features

- **Offline synthesis**: No internet connection required.
- **Streaming output**: Streams audio directly from the bundled PocketTTS ONNX runtime.
- **Voice cloning**: Uses a short reference clip instead of fixed speaker IDs.
- **Latest English model**: Bundles Kyutai's `english_2026-10_wer_rl` model (RL fine-tuned for lower word error rate) using mixed precision (INT8 backbone + FP32 flow/Mimi audio decoder) and fp16 KV caches.
- **Bundled default voice**: The plugin ships with a bundled reference clip and points to `assets/voices/nova.wav` by default (falling back to the CC0 `assets/voices/selfie.wav` clip).

## Installation

Download the latest release under the *Releases* section on the right. Follow the instructions on [COVAS:NEXT Plugins](https://ratherrude.github.io/Elite-Dangerous-AI-Integration/plugins/) to install the plugin.

Unpack the plugin into the `plugins` folder in the COVAS:NEXT AppData folder, leading to the following folder structure:
* `plugins`
    * `cn-plugin-pocket-tts`
        * `cn-plugin-pocket-tts.py`
        * `requirements.txt`
        * `deps`
        * `model`
        * `assets`
        * `__init__.py`
        * etc.
    * `OtherPlugin`

## Configuration

Select **PocketTTS (Local)** as your TTS provider in COVAS:NEXT.

The plugin exposes:
- **Advanced → TTS Settings (global)**:
  - **Fallback voice file**: Sets the default reference clip used when a character does not specify a custom clip. Relative voice names are resolved against the fallback file's directory and `assets/voices/`, trying `.wav` automatically if no extension is given.
  - **CPU Threads**: Number of ONNX Runtime intra-op CPU threads.
  - **Generation steps**: Higher values improve quality on LSD models at the cost of latency. Single-step compact models (`18m`/`7m`/`2m`) ignore extra steps automatically.
  - **Max tokens per inference pass**: Uses the official Pocket TTS chunking logic. The plugin first splits on sentence punctuation, then falls back to commas, semicolons, and colons when a segment is too long, while packing each pass up to the configured token limit. The default is `50`.
  - **Gap between passes (ms)**: Adds a short silence between multi-pass chunks so stitched output flows more naturally. Set it to `0` to disable the gap.
- **Character Settings → PocketTTS Voice (per character)**:
  - **Voice**: Choose a bundled voice clip from `assets/voices/` (`nova`, `selfie`, or any audio clips placed there) or enter a custom voice name/path.
  - **Custom reference audio (optional)**: File picker for a character-specific reference clip (`.wav`, `.flac`, `.ogg`, `.mp3`); overrides **Voice** when set, truncates clips longer than 15 seconds automatically, and caches the encoded voice state by content hash.
  - **Voice temperature (optional)**: Controls speech expressiveness per character. Leave blank to use each model bundle's default (`0.3` for retrained/`2026-10` models, `0.7` for legacy `2026-04` bundles).

## Additional Languages and Models

English (`english_2026-10_wer_rl`) is the only bundled model. The plugin automatically discovers complete bundles under `model/` and shows a **Language** selector when more than one is installed.

Supported downloadable bundles:
- **English variants**: `english_2026-10_wer_rl` (default, RL fine-tuned), `english_2026-10`, `english_18m_refl_2026-10` (18M fast), `english_7m_refl_2026-10` (7M fast), `english_2m_refl_2026-10` (2M experimental), `english_2026-04` (legacy)
- **Additional languages (6-layer fast)**: `dutch`, `french`, `german`, `italian`, `portuguese`, `spanish`
- **Additional languages (24-layer higher quality, slower)**: `french_24l`, `german_24l`, `italian_24l`, `portuguese_24l`, `spanish_24l`

Download an additional language or model bundle with the included script:

```bash
MODEL_BUNDLE=spanish ./scripts/download_pocket_tts_assets.sh
```

```powershell
.\scripts\download_pocket_tts_assets.ps1 -ModelBundle spanish
```

The script stores the complete bundle in `model/<bundle>/` without changing the bundled English files. Restart COVAS:NEXT after downloading, select the new model, and use a reference clip spoken in that language for best voice-cloning results.

## Model Formats

The packaged English bundle uses **mixed precision** (`flow_lm_main_int8.onnx` with FP32 `flow_lm_flow.onnx` and FP32 `mimi_decoder.onnx`), which matches Kyutai's recommended quantization strategy and avoids INT8 Mimi audio roughness. When more than one complete precision set (`mixed`, `int8`, `fp32`) is present for every installed model, the provider settings show a **Model format** selector.

To download the smaller all-INT8 variant for supported bundles instead of mixed precision:

```bash
MODEL_PRECISION=int8 ./scripts/download_pocket_tts_assets.sh
```

```powershell
.\scripts\download_pocket_tts_assets.ps1 -ModelPrecision int8
```

## Development

During development, clone the COVAS:NEXT repository and place your plugin project in the plugins folder.
Install the dependencies to your local `.venv` virtual environment using `pip`, by running this command in the `cn-plugin-pocket-tts` folder:

```bash
pip install -r requirements.txt
```

Follow the [COVAS:NEXT Plugin Development Guide](https://ratherrude.github.io/Elite-Dangerous-AI-Integration/plugins/Development/) for more information on developing plugins.

### Performance benchmark

Measure model loading, voice preparation, time to first audio, total synthesis time, and real-time factor for fixed 3-, 10-, and 50-word inputs:

```bash
python benchmarks/benchmark_synthesis.py
```

The runner performs one untimed 3-word warm-up by default. Use `--repeats 1` for a quick run, `--warmups 0` to include cold first-inference overhead, or `--json benchmark.json` to save results for comparison. Run the benchmark with the same Python version and hardware when comparing performance changes.

## Packaging

Use the `./pack.ps1` or `./pack.sh` scripts to package the plugin and any Python dependencies in the `deps` folder.

If the PocketTTS model assets are not present, the pack scripts automatically download the PocketTTS ONNX bundle into this layout:
- `model/english_2026-10_wer_rl/bundle.json`
- `model/english_2026-10_wer_rl/tokenizer.model`
- `model/english_2026-10_wer_rl/bos_before_voice.npy`
- `model/english_2026-10_wer_rl/flow_lm_main_int8.onnx`
- `model/english_2026-10_wer_rl/flow_lm_flow.onnx`
- `model/english_2026-10_wer_rl/mimi_decoder.onnx`
- `model/english_2026-10_wer_rl/mimi_encoder.onnx`
- `model/english_2026-10_wer_rl/text_conditioner.onnx`
- `assets/voices/selfie.wav` (alongside tracked `assets/voices/nova.wav`)

You can also download the assets explicitly:
- Linux/macOS: `./scripts/download_pocket_tts_assets.sh`
- Windows: `./scripts/download_pocket_tts_assets.ps1`

## Licensing and Acceptable Use

- The bundled PocketTTS model weights are derived from Kyutai PocketTTS (`kyutai/pocket-tts`) and are licensed under **CC-BY-4.0** (attribution, license link, and modification notice included in `THIRD_PARTY_NOTICES.md`).
- **Voice cloning and prohibited use:** Per Kyutai's model terms, use of Pocket TTS must comply with applicable laws and must not involve voice impersonation or cloning without explicit and lawful consent, deception/misinformation, or harmful/unlawful content.
- The bundled fallback reference voice `selfie.wav` comes from `kyutai/tts-voices/voice-donations` and is released under **CC0-1.0**.
- Full third-party attributions and dependency licenses are included in `THIRD_PARTY_NOTICES.md` and are packaged into the release zip.

## Releasing

This project includes a GitHub Actions workflow that automatically creates releases. To create a new release:

1. Tag your commit with a version number:
   ```bash
   git tag v1.0.0
   ```
2. Push the tag to GitHub:
   ```bash
   git push origin v1.0.0
   ```

The workflow automatically downloads the PocketTTS assets, builds the plugin, and creates a GitHub Release with the zip file attached.

## Acknowledgements

- [COVAS:NEXT](https://github.com/RatherRude/Elite-Dangerous-AI-Integration)
- [onnxruntime](https://github.com/microsoft/onnxruntime) - Local inference runtime.
- [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) - The underlying TTS model.
- [stephvax/pocket-tts-onnx](https://huggingface.co/stephvax/pocket-tts-onnx) & [VolgaGerm/PocketTTS.cpp](https://github.com/VolgaGerm/PocketTTS.cpp) - ONNX export graphs and tooling.
- [btxev3/pocket-tts-onnx](https://huggingface.co/btxev3/pocket-tts-onnx) - Additional language and compact ONNX bundles.
- [KevinAHM/pocket-tts-onnx](https://huggingface.co/KevinAHM/pocket-tts-onnx) - Original ONNX Python helper.
