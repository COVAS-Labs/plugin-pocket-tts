#!/usr/bin/env python3
"""Measure Pocket TTS model loading and end-to-end streaming synthesis."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import types


PLUGIN_DIR = Path(__file__).resolve().parents[1]
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

INPUTS = {
    3: "Systems are ready.",
    10: "All navigation systems are online and ready for departure now.",
    50: (
        "Commander, all primary flight systems are online and ready for departure. "
        "Navigation sensors confirm a clear route through the nearby sector, while "
        "engines maintain stable output and life support reports normal conditions. "
        "Awaiting your final command before initiating launch procedures and "
        "transferring control to automated guidance for the planned mission."
    ),
}


def _install_host_shims() -> None:
    """Provide the small part of the COVAS:NEXT API needed to load the model class."""
    try:
        import lib.PluginHelper  # noqa: F401
        return
    except ImportError:
        pass

    lib = types.ModuleType("lib")
    lib.__path__ = []
    sys.modules["lib"] = lib

    plugin_helper = types.ModuleType("lib.PluginHelper")

    class TTSModel:
        def __init__(self, model_id: str):
            self.id = model_id

    plugin_helper.TTSModel = TTSModel
    sys.modules[plugin_helper.__name__] = plugin_helper

    setting_definitions = types.ModuleType("lib.PluginSettingDefinitions")
    for name in (
        "PluginSettings",
        "ModelProviderDefinition",
        "SettingsGrid",
        "ParagraphSetting",
        "SelectOption",
        "SelectSetting",
        "TextSetting",
        "NumericalSetting",
        "FileSetting",
    ):
        setattr(setting_definitions, name, type(name, (), {}))
    sys.modules[setting_definitions.__name__] = setting_definitions

    plugin_base = types.ModuleType("lib.PluginBase")
    plugin_base.PluginBase = type("PluginBase", (), {})
    plugin_base.PluginManifest = type("PluginManifest", (), {})
    sys.modules[plugin_base.__name__] = plugin_base

    logger = types.ModuleType("lib.Logger")
    logger.log = lambda _level, _message: None
    sys.modules[logger.__name__] = logger


def _load_plugin_module():
    _install_host_shims()
    module_path = PLUGIN_DIR / "cn-plugin-pocket-tts.py"
    spec = importlib.util.spec_from_file_location("cn_plugin_pocket_tts", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load plugin module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3, help="Timed runs per input (default: 3)")
    parser.add_argument("--warmups", type=int, default=1, help="Untimed 3-word runs (default: 1)")
    parser.add_argument("--steps", type=int, default=2, help="Generation steps (default: 2)")
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument("--model-bundle", default="english_2026-10_wer_rl")
    parser.add_argument("--model-format", choices=("mixed", "int8", "fp32"), default="mixed")
    parser.add_argument("--voice", type=Path, default=PLUGIN_DIR / "assets" / "voices" / "nova.wav")
    parser.add_argument("--json", type=Path, help="Also write machine-readable results to this file")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.warmups < 0:
        parser.error("--warmups cannot be negative")
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    return args


def _run_once(model, text: str) -> dict[str, float]:
    started = time.perf_counter()
    chunks = iter(model.synthesize(text, ""))
    first_chunk = next(chunks)
    first_audio_seconds = time.perf_counter() - started
    byte_count = len(first_chunk)
    chunk_count = 1
    for chunk in chunks:
        byte_count += len(chunk)
        chunk_count += 1
    total_seconds = time.perf_counter() - started
    audio_seconds = byte_count / (model.TARGET_SAMPLE_RATE * 2)
    return {
        "first_audio_seconds": first_audio_seconds,
        "total_seconds": total_seconds,
        "audio_seconds": audio_seconds,
        "real_time_factor": total_seconds / audio_seconds,
        "chunk_count": chunk_count,
    }


def _mean(runs: list[dict[str, float]], key: str) -> float:
    return statistics.fmean(run[key] for run in runs)


def main() -> int:
    args = _parse_args()
    for expected_words, text in INPUTS.items():
        actual_words = len(text.split())
        if actual_words != expected_words:
            raise AssertionError(f"Expected {expected_words} words, found {actual_words}: {text}")

    module = _load_plugin_module()
    model = module.PocketTTSModel(
        plugin_dir=str(PLUGIN_DIR),
        model_dir=str(PLUGIN_DIR / "model"),
        reference_audio_path=str(args.voice),
        num_steps=args.steps,
        language_bundle=args.model_bundle,
        model_format=args.model_format,
        onnx_threads=args.threads,
    )

    load_started = time.perf_counter()
    tts = model._load_model()
    model_load_seconds = time.perf_counter() - load_started

    voice_path = model._resolve_reference_audio_path(str(args.voice), "")
    voice_started = time.perf_counter()
    tts.prepare_voice_state(voice_path)
    voice_prepare_seconds = time.perf_counter() - voice_started

    for _ in range(args.warmups):
        _run_once(model, INPUTS[3])

    results = []
    for word_count, text in INPUTS.items():
        runs = [_run_once(model, text) for _ in range(args.repeats)]
        results.append({"words": word_count, "text": text, "runs": runs})

    print(f"Python: {platform.python_version()} | Platform: {platform.platform()}")
    print(
        f"Model: {args.model_bundle}/{args.model_format} | Steps: {args.steps} | "
        f"Threads: {args.threads} | Warmups: {args.warmups} | Repeats: {args.repeats}"
    )
    print(f"Model load: {model_load_seconds:.3f}s | Voice preparation: {voice_prepare_seconds:.3f}s")
    print()
    print(f"{'Words':>5}  {'First audio':>11}  {'Total':>9}  {'Audio':>9}  {'RTF':>7}")
    for result in results:
        runs = result["runs"]
        print(
            f"{result['words']:>5}  "
            f"{_mean(runs, 'first_audio_seconds'):>10.3f}s  "
            f"{_mean(runs, 'total_seconds'):>8.3f}s  "
            f"{_mean(runs, 'audio_seconds'):>8.3f}s  "
            f"{_mean(runs, 'real_time_factor'):>7.3f}"
        )

    if args.json:
        payload = {
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "model_bundle": args.model_bundle,
                "model_format": args.model_format,
                "steps": args.steps,
                "threads": args.threads,
                "warmups": args.warmups,
                "repeats": args.repeats,
            },
            "model_load_seconds": model_load_seconds,
            "voice_prepare_seconds": voice_prepare_seconds,
            "results": results,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
