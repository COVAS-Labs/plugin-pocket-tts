"""Pocket TTS plugin for COVAS:NEXT using a vendored ONNX runtime."""

from typing import override, Iterable, Any, Optional
import os
import re
import sys
import threading

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
DEPS_DIR = os.path.join(PLUGIN_DIR, "deps")

if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)

import numpy as np
import sentencepiece as spm

try:
    from .vendor.pocket_tts_onnx import PocketTTSOnnx
except ImportError:
    from vendor.pocket_tts_onnx import PocketTTSOnnx

from lib.PluginHelper import TTSModel
from lib.PluginSettingDefinitions import (
    PluginSettings,
    ModelProviderDefinition,
    SettingsGrid,
    ParagraphSetting,
    SelectOption,
    SelectSetting,
    NumericalSetting,
)
try:
    from lib.PluginSettingDefinitions import FileSetting
except ImportError:
    FileSetting = dict  # type: ignore[assignment]
from lib.PluginBase import PluginBase, PluginManifest
from lib.Logger import log

DEFAULT_LANGUAGE_BUNDLE = "english_2026-10_wer_rl"
PREFERRED_DEFAULT_BUNDLES = (
    "english_2026-10_wer_rl",
    "english_2026-10",
    "english_2026-04",
)
MODEL_FORMAT_FILES = {
    "mixed": ("flow_lm_main_int8.onnx", "flow_lm_flow.onnx", "mimi_decoder.onnx"),
    "int8": ("flow_lm_main_int8.onnx", "flow_lm_flow_int8.onnx", "mimi_decoder_int8.onnx"),
    "fp32": ("flow_lm_main.onnx", "flow_lm_flow.onnx", "mimi_decoder.onnx"),
}
MODEL_FORMAT_LABELS = {
    "mixed": "Mixed (INT8 + FP32 Audio)",
    "int8": "INT8",
    "fp32": "FP32",
}
LANGUAGE_LABELS = {
    "english_2026-10_wer_rl": "English (2026-10 WER-RL)",
    "english_2026-10": "English (2026-10)",
    "english_18m_refl_2026-10": "English (18M Fast)",
    "english_7m_refl_2026-10": "English (7M Fast)",
    "english_2m_refl_2026-10": "English (2M Experimental)",
    "english_2026-04": "English (2026-04 Legacy)",
    "dutch": "Dutch",
    "french": "French",
    "french_24l": "French (24-layer)",
    "german": "German",
    "german_24l": "German (24-layer)",
    "italian": "Italian",
    "italian_24l": "Italian (24-layer)",
    "portuguese": "Portuguese",
    "portuguese_24l": "Portuguese (24-layer)",
    "spanish": "Spanish",
    "spanish_24l": "Spanish (24-layer)",
}
DEFAULT_ONNX_THREADS = min(4, max(1, (os.cpu_count() or 1) // 2))
SUPPORTED_VOICE_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")
SUPPORTED_VOICE_VECTOR_EXTENSIONS = (".npy",)
MAX_VOICE_FILE_BYTES = 25 * 1024 * 1024
CUSTOM_VOICE_OPTION = "custom"
BUNDLED_VOICE_LABELS = {
    "nova": "Nova (bundled)",
    "selfie": "Selfie (bundled)",
}
SETTINGS_SCHEMA_VERSION = 1

_ENDS_WITH_DECIMAL_NUMBER = re.compile(r"\d[.,]\d+\W*$")
_CLOSERS = "\"'\u201d\u2019)]\u00bb"
_CLOSERS_OR_PARTIAL = _CLOSERS + "\ufffd"
_MAX_CLOSER_TOKENS = 8
_TITLES = {
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Rev.", "vs.", "e.g.", "i.e.",
    "M.", "MM.", "Sr.", "Sra.", "Srta.", "Dra.", "Sig.", "Dott.", "Dhr.", "Mevr.",
    "sr.", "sra.", "srta.", "dr.", "dra.", "prof.", "sig.", "dott.", "dhr.", "mevr.",
}


def _bundle_voices_dir(model_dir: str, language_bundle: str) -> str:
    return os.path.join(model_dir, language_bundle, "voices")


def _bundle_has_mimi_encoder(model_dir: str, language_bundle: str) -> bool:
    bundle_dir = os.path.join(model_dir, language_bundle)
    return any(
        os.path.isfile(os.path.join(bundle_dir, filename))
        for filename in ("mimi_encoder.onnx", "mimi_encoder_int8.onnx")
    )


def _scan_voice_dir(voice_dir: str, extensions: tuple[str, ...]) -> dict[str, str]:
    try:
        entries = sorted(os.listdir(voice_dir))
    except OSError:
        return {}

    discovered: dict[str, str] = {}
    seen_lower: set[str] = set()
    for entry in entries:
        if entry.startswith("."):
            continue
        full_path = os.path.join(voice_dir, entry)
        if not os.path.isfile(full_path):
            continue
        stem, ext = os.path.splitext(entry)
        if ext.lower() not in extensions or not stem:
            continue
        lower = stem.lower()
        if lower == CUSTOM_VOICE_OPTION or lower in seen_lower:
            continue
        seen_lower.add(lower)
        discovered[stem] = full_path
    return discovered


def _discover_bundled_voice_paths(
    voice_dir: str,
    model_dir: Optional[str] = None,
    language_bundle: Optional[str] = None,
) -> dict[str, str]:
    """Discover voices for a bundle: pre-encoded vectors from `model/<bundle>/voices/`
    plus shared reference audio files from `assets/voices/` (vectors take precedence).
    """
    discovered: dict[str, str] = {}
    seen_lower: set[str] = set()

    if model_dir and language_bundle:
        model_vectors = _scan_voice_dir(
            _bundle_voices_dir(model_dir, language_bundle),
            SUPPORTED_VOICE_VECTOR_EXTENSIONS,
        )
        for stem, full_path in model_vectors.items():
            discovered[stem] = full_path
            seen_lower.add(stem.lower())

    include_shared_audio = (
        not (model_dir and language_bundle)
        or _bundle_has_mimi_encoder(model_dir, language_bundle)
    )
    if include_shared_audio:
        for stem, full_path in _scan_voice_dir(voice_dir, SUPPORTED_VOICE_EXTENSIONS).items():
            if stem.lower() not in seen_lower:
                discovered[stem] = full_path
                seen_lower.add(stem.lower())

    ordered: dict[str, str] = {}
    for preferred in ("nova", "selfie"):
        for stem in list(discovered):
            if stem.lower() == preferred:
                ordered[stem] = discovered.pop(stem)
                break
    for stem in sorted(discovered, key=str.casefold):
        ordered[stem] = discovered[stem]
    return ordered


def _voice_display_label(stem: str) -> str:
    lower = stem.lower()
    if lower in BUNDLED_VOICE_LABELS:
        return BUNDLED_VOICE_LABELS[lower]
    return stem.replace("_", " ").replace("-", " ").title()


def _discover_bundled_voices(
    voice_dir: str,
    model_dir: Optional[str] = None,
    language_bundle: Optional[str] = None,
) -> list[tuple[str, str]]:
    return [
        (stem, _voice_display_label(stem))
        for stem in _discover_bundled_voice_paths(
            voice_dir,
            model_dir=model_dir,
            language_bundle=language_bundle,
        )
    ]


def _build_voice_settings_config(
    bundled_voices: list[tuple[str, str]],
    default_voice: str,
    *,
    allow_custom_audio: bool = True,
) -> list[SettingsGrid]:
    voice_options = [
        SelectOption(
            key=voice_key,
            label=voice_label,
            value=voice_key,
            disabled=False,
        )
        for voice_key, voice_label in bundled_voices
    ]
    if allow_custom_audio:
        voice_options.append(
            SelectOption(
                key=CUSTOM_VOICE_OPTION,
                label="Custom reference audio",
                value=CUSTOM_VOICE_OPTION,
                disabled=False,
            )
        )

    effective_default = default_voice
    valid_keys = {voice_key for voice_key, _ in bundled_voices}
    if effective_default not in valid_keys:
        effective_default = bundled_voices[0][0] if bundled_voices else (CUSTOM_VOICE_OPTION if allow_custom_audio else "nova")

    fields: list[Any] = [
        ParagraphSetting(
            key="voice_help",
            label=None,
            type="paragraph",
            readonly=False,
            placeholder=None,
            content=(
                "Choose a bundled voice or select Custom reference audio to pick a clip "
                "(.wav, .flac, .ogg, .mp3) for this character. Only clone voices with explicit "
                "and lawful consent."
                if allow_custom_audio
                else "Choose one of the pre-encoded voices available for this model."
            ),
        ),
        SelectSetting(
            key="voice",
            label="Voice",
            type="select",
            readonly=False,
            placeholder=effective_default,
            default_value=effective_default,
            select_options=voice_options,
            multi_select=False,
        ),
    ]
    if allow_custom_audio:
        fields.append(
            {
                "key": "custom_voice_file",
                "type": "condition",
                "condition": {
                    "key": "voice",
                    "operator": "eq",
                    "value": CUSTOM_VOICE_OPTION,
                    "default_show": False,
                },
                "fields": [
                    FileSetting(
                        key="voice_file",
                        label="Reference audio file",
                        type="file",
                        readonly=False,
                        placeholder="Select a reference clip (.wav, .flac, .ogg, .mp3)",
                        default_value=None,
                        allowed_extensions=list(SUPPORTED_VOICE_EXTENSIONS),
                        allowed_mime_types=["audio/*"],
                        max_size_bytes=MAX_VOICE_FILE_BYTES,
                    ),
                ],
            }
        )

    return [
        SettingsGrid(
            key="voice",
            label="PocketTTS Voice",
            fields=fields,
        )
    ]


def _migrate_settings(settings: dict[str, Any], from_version: int) -> None:
    if from_version == 0:
        try:
            if int(settings.get("onnx_threads", DEFAULT_ONNX_THREADS)) > 4:
                settings["onnx_threads"] = 4
        except (TypeError, ValueError):
            pass


def _apply_pending_migrations(settings: dict[str, Any]) -> None:
    try:
        version = int(settings.get("settings_version", 0))
    except (TypeError, ValueError):
        version = 0

    while version < SETTINGS_SCHEMA_VERSION:
        _migrate_settings(settings, version)
        version += 1
        settings["settings_version"] = version


def _discover_model_formats(model_dir: str, language_bundle: str) -> list[str]:
    bundle_dir = os.path.join(model_dir, language_bundle)
    return [
        model_format
        for model_format, filenames in MODEL_FORMAT_FILES.items()
        if all(os.path.isfile(os.path.join(bundle_dir, filename)) for filename in filenames)
    ]


def _discover_model_bundles(model_dir: str) -> list[str]:
    try:
        bundle_names = sorted(os.listdir(model_dir))
    except OSError:
        return []

    bundles = []
    for bundle_name in bundle_names:
        bundle_dir = os.path.join(model_dir, bundle_name)
        required_files = ("bundle.json", "tokenizer.model")
        has_encoder = _bundle_has_mimi_encoder(model_dir, bundle_name)
        has_vectors = bool(
            _scan_voice_dir(
                _bundle_voices_dir(model_dir, bundle_name),
                SUPPORTED_VOICE_VECTOR_EXTENSIONS,
            )
        )
        has_text_conditioner = any(
            os.path.isfile(os.path.join(bundle_dir, filename))
            for filename in ("text_conditioner.onnx", "text_conditioner_int8.onnx")
        )
        if (
            not os.path.isdir(bundle_dir)
            or not all(os.path.isfile(os.path.join(bundle_dir, filename)) for filename in required_files)
            or not (has_encoder or has_vectors)
            or not has_text_conditioner
        ):
            continue
        if _discover_model_formats(model_dir, bundle_name):
            bundles.append(bundle_name)
    return bundles


def _default_model_bundle(model_bundles: list[str]) -> str:
    for preferred_bundle in PREFERRED_DEFAULT_BUNDLES:
        if preferred_bundle in model_bundles:
            return preferred_bundle
    return model_bundles[0] if model_bundles else DEFAULT_LANGUAGE_BUNDLE


def _shared_model_formats(model_dir: str, model_bundles: list[str]) -> list[str]:
    if not model_bundles:
        return []
    formats = set(_discover_model_formats(model_dir, model_bundles[0]))
    for model_bundle in model_bundles[1:]:
        formats.intersection_update(_discover_model_formats(model_dir, model_bundle))
    return [model_format for model_format in MODEL_FORMAT_FILES if model_format in formats]


class PocketTTSModel(TTSModel):
    """PocketTTS text-to-speech model implementation."""

    DEFAULT_LANGUAGE_BUNDLE = DEFAULT_LANGUAGE_BUNDLE
    DEFAULT_TEMPERATURE: Optional[float] = None
    DEFAULT_INTER_PASS_GAP_MS = 150
    DEFAULT_MAX_TOKENS = 50
    DEFAULT_DECODE_CHUNK_FRAMES = 4
    TARGET_SAMPLE_RATE = 24000
    STREAM_CHUNK_SAMPLES = 2400

    def __init__(
        self,
        plugin_dir: str,
        model_dir: str,
        default_voice: str = "nova",
        num_steps: int = 2,
        language_bundle: str = DEFAULT_LANGUAGE_BUNDLE,
        model_format: str = "mixed",
        inter_pass_gap_ms: int = DEFAULT_INTER_PASS_GAP_MS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        onnx_threads: int = DEFAULT_ONNX_THREADS,
        decode_chunk_frames: int = DEFAULT_DECODE_CHUNK_FRAMES,
    ):
        super().__init__("pocket-tts")
        self.plugin_dir = plugin_dir
        self.model_dir = model_dir
        self.voices_dir = os.path.join(self.plugin_dir, "assets", "voices")
        self.language_bundle = language_bundle
        discovered_voices = _discover_bundled_voice_paths(
            self.voices_dir,
            model_dir=self.model_dir,
            language_bundle=self.language_bundle,
        )
        requested_default = (default_voice or "").strip()
        if requested_default and any(stem.lower() == requested_default.lower() for stem in discovered_voices):
            self.default_voice = next(
                stem for stem in discovered_voices if stem.lower() == requested_default.lower()
            )
        elif discovered_voices:
            self.default_voice = next(iter(discovered_voices))
        else:
            self.default_voice = requested_default or "nova"
        self.num_steps = max(int(num_steps), 1)
        self.model_format = model_format
        self.inter_pass_gap_ms = max(int(inter_pass_gap_ms), 0)
        self.max_tokens = max(int(max_tokens), 1)
        self.onnx_threads = max(1, int(onnx_threads))
        self.decode_chunk_frames = max(1, int(decode_chunk_frames))

        self._tts: Optional[PocketTTSOnnx] = None
        self._load_lock = threading.Lock()
        self._synthesis_lock = threading.Lock()
        threading.Thread(target=self._warmup, name="pocket-tts-warmup", daemon=True).start()

    @property
    def voice_settings_config(self) -> list[SettingsGrid]:
        bundled_voices = _discover_bundled_voices(
            self.voices_dir,
            model_dir=self.model_dir,
            language_bundle=self.language_bundle,
        )
        return _build_voice_settings_config(
            bundled_voices,
            self.default_voice,
            allow_custom_audio=_bundle_has_mimi_encoder(self.model_dir, self.language_bundle),
        )

    def _warmup(self) -> None:
        try:
            next(self.synthesize("Hi.", ""), None)
            log("info", "PocketTTS warmup complete")
        except Exception as exc:
            log("warning", f"PocketTTS warmup failed: {exc}")

    def _load_model(self) -> PocketTTSOnnx:
        if self._tts is not None:
            return self._tts

        with self._load_lock:
            if self._tts is not None:
                return self._tts

            bundle_dir = os.path.join(self.model_dir, self.language_bundle)
            bundle_manifest = os.path.join(bundle_dir, "bundle.json")
            if not os.path.isfile(bundle_manifest):
                raise FileNotFoundError(
                    "Missing PocketTTS ONNX bundle manifest. "
                    f"Expected {bundle_manifest}."
                )

            log(
                "info",
                f"Loading PocketTTS ONNX bundle from {bundle_dir} with {self.num_steps} generation steps",
            )
            self._tts = PocketTTSOnnx(
                models_dir=self.model_dir,
                language=self.language_bundle,
                precision=self.model_format,
                temperature=self.DEFAULT_TEMPERATURE,
                lsd_steps=self.num_steps,
                num_threads=self.onnx_threads,
            )
            log("info", f"PocketTTS sample rate: {self._tts.sample_rate} Hz")
            return self._tts

    def _resolve_bundled_voice_path(self, requested_voice: str) -> str:
        bundled = _discover_bundled_voice_paths(
            self.voices_dir,
            model_dir=self.model_dir,
            language_bundle=self.language_bundle,
        )
        if not bundled:
            raise FileNotFoundError(
                f"No PocketTTS voice files found for bundle '{self.language_bundle}' "
                f"in '{_bundle_voices_dir(self.model_dir, self.language_bundle)}' or '{self.voices_dir}'."
            )

        by_lower = {stem.lower(): path for stem, path in bundled.items()}
        requested = (requested_voice or "").strip()
        if requested:
            key = requested.lower()
            if key == "bria":
                key = "selfie"
            if key in by_lower:
                return by_lower[key]

        default_key = self.default_voice.lower()
        if default_key in by_lower:
            return by_lower[default_key]

        return next(iter(bundled.values()))

    def _pcm16_chunks(self, samples: np.ndarray, source_sample_rate: int) -> Iterable[bytes]:
        if source_sample_rate != self.TARGET_SAMPLE_RATE:
            raise RuntimeError(
                f"PocketTTS ONNX returned {source_sample_rate} Hz audio, expected {self.TARGET_SAMPLE_RATE} Hz"
            )

        pcm = (np.asarray(samples, dtype=np.float32) * 32767.0).clip(-32768, 32767).astype(np.int16)
        for start in range(0, len(pcm), self.STREAM_CHUNK_SAMPLES):
            yield pcm[start : start + self.STREAM_CHUNK_SAMPLES].tobytes()

    def _inter_pass_silence_chunks(self) -> Iterable[bytes]:
        silence_samples = int(round(self.TARGET_SAMPLE_RATE * (self.inter_pass_gap_ms / 1000.0)))
        if silence_samples <= 0:
            return

        silence = np.zeros((silence_samples,), dtype=np.float32)
        yield from self._pcm16_chunks(silence, self.TARGET_SAMPLE_RATE)

    @staticmethod
    def _is_inner_punctuation(
        list_of_tokens: list[int],
        segment_start_idx: int,
        tokenizer: spm.SentencePieceProcessor,
    ) -> bool:
        """Keep decimals, thousands separators, URLs, and title abbreviations intact."""
        after = tokenizer.Decode(list_of_tokens[segment_start_idx - 1 : segment_start_idx + 1])
        if len(after) >= 2 and after[1].isalnum():
            return True
        window_start = max(0, segment_start_idx - 6)
        words = tokenizer.Decode(list_of_tokens[window_start:segment_start_idx]).split()
        return bool(words) and words[-1] in _TITLES and (len(words) > 1 or window_start == 0)

    @staticmethod
    def _skip_closers(
        list_of_tokens: list[int],
        segment_start_idx: int,
        tokenizer: spm.SentencePieceProcessor,
    ) -> Optional[int]:
        """Keep closing quotes/brackets attached to the sentence they terminate."""
        punctuation = tokenizer.Decode(list_of_tokens[segment_start_idx - 1 : segment_start_idx])
        start = segment_start_idx
        stop = min(len(list_of_tokens), segment_start_idx + _MAX_CLOSER_TOKENS)
        for end in range(segment_start_idx + 1, stop + 1):
            window = tokenizer.Decode(list_of_tokens[segment_start_idx - 1 : end])
            after = window[len(punctuation) :]
            if after.lstrip(_CLOSERS).startswith((",", ";", ":")):
                return None
            if not after or any(ch not in _CLOSERS_OR_PARTIAL for ch in after):
                break
            if "\ufffd" not in after:
                start = end
        return start

    @staticmethod
    def _marker_tokens(
        tokenizer: spm.SentencePieceProcessor,
        marks: tuple[str, ...],
    ) -> list[int]:
        pieces = [mark + closer for mark in marks for closer in ("", *_CLOSERS)]
        return [t for p in pieces for t in tokenizer.Encode(p) if tokenizer.Decode([t]) == p]

    def _find_boundary_indices(
        self,
        list_of_tokens: list[int],
        boundary_tokens: list[int],
        tokenizer: Optional[spm.SentencePieceProcessor] = None,
        skip_inner_punctuation: bool = False,
    ) -> list[int]:
        boundary_set = set(boundary_tokens)
        indices = [0]
        previous_was_boundary = False
        for index, token in enumerate(list_of_tokens):
            if token in boundary_set:
                previous_was_boundary = True
            else:
                if previous_was_boundary:
                    if (
                        skip_inner_punctuation
                        and tokenizer is not None
                        and self._is_inner_punctuation(list_of_tokens, index, tokenizer)
                    ):
                        previous_was_boundary = False
                        continue
                    start = (
                        index
                        if tokenizer is None
                        else self._skip_closers(list_of_tokens, index, tokenizer)
                    )
                    if start is not None and start < len(list_of_tokens):
                        indices.append(start)
                previous_was_boundary = False
        indices.append(len(list_of_tokens))
        return indices

    def _segments_from_boundaries(
        self,
        tokenizer: spm.SentencePieceProcessor,
        list_of_tokens: list[int],
        boundary_indices: list[int],
    ) -> list[tuple[int, str]]:
        segments = []
        for index in range(len(boundary_indices) - 1):
            start = boundary_indices[index]
            end = boundary_indices[index + 1]
            text = tokenizer.Decode(list_of_tokens[start:end])
            segments.append((end - start, text))
        return segments

    def _group_text_for_inference(self, text: str) -> list[str]:
        tts = self._load_model()
        try:
            prepared_text, _ = tts._prepare_text_prompt(text)
        except ValueError:
            return []
        prepared_text = prepared_text.strip()
        if not prepared_text:
            return []

        tokenizer = tts.tokenizer
        list_of_tokens = tokenizer.Encode(prepared_text)

        end_of_sentence_tokens = self._marker_tokens(tokenizer, (".", "!", "...", "?"))
        sentence_boundaries = self._find_boundary_indices(
            list_of_tokens,
            end_of_sentence_tokens,
            tokenizer=tokenizer,
            skip_inner_punctuation=True,
        )
        token_count_and_sentences = self._segments_from_boundaries(
            tokenizer,
            list_of_tokens,
            sentence_boundaries,
        )

        fallback_tokens = self._marker_tokens(tokenizer, (",", ";", ":"))
        refined_segments: list[tuple[int, str]] = []
        for token_count, sentence in token_count_and_sentences:
            if token_count <= self.max_tokens:
                refined_segments.append((token_count, sentence))
                continue

            sub_tokens = tokenizer.Encode(sentence.strip())
            sub_boundaries = self._find_boundary_indices(
                sub_tokens,
                fallback_tokens,
                tokenizer=tokenizer,
                skip_inner_punctuation=True,
            )
            sub_segments = self._segments_from_boundaries(tokenizer, sub_tokens, sub_boundaries)
            if len(sub_segments) > 1:
                refined_segments.extend(sub_segments)
            else:
                refined_segments.append((token_count, sentence))

        glued_segments: list[tuple[int, str]] = []
        for token_count, sentence in refined_segments:
            if (
                glued_segments
                and _ENDS_WITH_DECIMAL_NUMBER.search(glued_segments[-1][1])
                and (
                    glued_segments[-1][0] + token_count <= self.max_tokens
                    or not _ENDS_WITH_DECIMAL_NUMBER.search(sentence)
                )
            ):
                prev_tokens, prev_text = glued_segments[-1]
                glued_segments[-1] = (
                    prev_tokens + token_count,
                    prev_text.rstrip() + " " + sentence.strip(),
                )
            else:
                glued_segments.append((token_count, sentence))
        refined_segments = glued_segments

        chunks: list[str] = []
        current_chunk = ""
        current_chunk_token_count = 0
        for token_count, sentence in refined_segments:
            if current_chunk == "":
                current_chunk = sentence
                current_chunk_token_count = token_count
                continue

            if current_chunk_token_count + token_count > self.max_tokens:
                chunks.append(current_chunk.strip())
                current_chunk = sentence
                current_chunk_token_count = token_count
            else:
                current_chunk += " " + sentence
                current_chunk_token_count += token_count

        if current_chunk != "":
            chunks.append(current_chunk.strip())

        for chunk in chunks:
            chunk_tokens = tokenizer.Encode(chunk.strip())
            if len(chunk_tokens) > self.max_tokens:
                log(
                    "warning",
                    f"PocketTTS chunk has {len(chunk_tokens)} tokens (max {self.max_tokens}), generation may skip words: '{chunk[:50]}...'",
                )

        return chunks

    def _is_plugin_file(self, value: Any) -> bool:
        return (
            value is not None
            and hasattr(value, "as_temp_path")
            and hasattr(value, "sha256")
            and callable(value.as_temp_path)
        )

    def _prepare_synthesis_voice(
        self,
        tts: PocketTTSOnnx,
        voice: str,
        voice_file: Any = None,
    ) -> tuple[str, Optional[str]]:
        selected_voice = (voice or "").strip()
        if selected_voice.lower() == CUSTOM_VOICE_OPTION:
            if self._is_plugin_file(voice_file):
                cache_key = f"plugin-file:{voice_file.sha256}"
                if not tts.has_cached_voice_state(cache_key):
                    with voice_file.as_temp_path() as temp_path:
                        tts.prepare_voice_state(temp_path, cache_key=cache_key)
                return "", cache_key
            log("warning", "Custom reference audio selected without a file; falling back to default voice")
            return self._resolve_bundled_voice_path(""), None

        return self._resolve_bundled_voice_path(selected_voice), None

    def _synthesize(
        self,
        text: str,
        voice: str = "",
        voice_file: Any = None,
    ) -> Iterable[bytes]:
        if not text.strip():
            return

        tts = self._load_model()
        text_passes = self._group_text_for_inference(text)
        if not text_passes:
            return

        with self._synthesis_lock:
            reference_audio_path, voice_cache_key = self._prepare_synthesis_voice(
                tts,
                voice,
                voice_file=voice_file,
            )
            yielded_audio = False
            log(
                "info",
                "Streaming PocketTTS audio for "
                f"{len(text)} characters across {len(text_passes)} inference pass(es) "
                f"with max {self.max_tokens} token(s) per pass",
            )
            for pass_index, text_pass in enumerate(text_passes):
                pass_yielded_audio = False
                for audio_chunk in tts.stream(
                    text_pass,
                    voice=reference_audio_path,
                    voice_cache_key=voice_cache_key,
                    decode_chunk_frames=self.decode_chunk_frames,
                ):
                    chunk = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
                    if chunk.size == 0:
                        continue
                    yielded_audio = True
                    pass_yielded_audio = True
                    for pcm_chunk in self._pcm16_chunks(chunk, tts.sample_rate):
                        yield pcm_chunk

                if pass_yielded_audio and pass_index < len(text_passes) - 1:
                    yield from self._inter_pass_silence_chunks()

            if not yielded_audio:
                raise RuntimeError("PocketTTS returned no audio")

    @override
    def synthesize(self, text: str, voice: str) -> Iterable[bytes]:
        yield from self._synthesize(text, voice=voice)

    def synthesize_with_settings(self, text: str, settings: dict[str, Any]) -> Iterable[bytes]:
        """COVAS character-scoped voice API; never mutate model defaults."""
        voice = str(settings.get("voice") or "").strip()
        voice_file = settings.get("voice_file")
        yield from self._synthesize(
            text,
            voice=voice,
            voice_file=voice_file,
        )


class PocketTTSPlugin(PluginBase):
    """Plugin providing PocketTTS services."""

    settings_schema_version = SETTINGS_SCHEMA_VERSION

    def __init__(self, plugin_manifest: PluginManifest):
        super().__init__(plugin_manifest)

        self.plugin_dir = PLUGIN_DIR
        self.model_dir = os.path.join(self.plugin_dir, "model")
        self.default_reference_audio_dir = os.path.join(self.plugin_dir, "assets", "voices")
        model_bundles = _discover_model_bundles(self.model_dir)
        model_formats = _shared_model_formats(self.model_dir, model_bundles)
        default_bundle = _default_model_bundle(model_bundles)
        bundled_voices = _discover_bundled_voices(
            self.default_reference_audio_dir,
            model_dir=self.model_dir,
            language_bundle=default_bundle,
        )
        self.default_voice = bundled_voices[0][0] if bundled_voices else "nova"
        default_voice_settings_config = _build_voice_settings_config(
            bundled_voices,
            self.default_voice,
            allow_custom_audio=_bundle_has_mimi_encoder(self.model_dir, default_bundle)
            if model_bundles
            else True,
        )
        provider_fields = []
        if len(model_bundles) > 1:
            provider_fields.append(
                SelectSetting(
                    key="language_bundle",
                    label="Language",
                    type="select",
                    readonly=False,
                    placeholder=None,
                    default_value=default_bundle,
                    select_options=[
                        SelectOption(
                            key=model_bundle,
                            label=LANGUAGE_LABELS.get(model_bundle, model_bundle),
                            value=model_bundle,
                            disabled=False,
                        )
                        for model_bundle in model_bundles
                    ],
                    multi_select=False,
                )
            )
        if len(model_formats) > 1:
            provider_fields.append(
                SelectSetting(
                    key="model_format",
                    label="Model format",
                    type="select",
                    readonly=False,
                    placeholder=None,
                    default_value=model_formats[0],
                    select_options=[
                        SelectOption(
                            key=model_format,
                            label=MODEL_FORMAT_LABELS.get(model_format, model_format.upper()),
                            value=model_format,
                            disabled=False,
                        )
                        for model_format in model_formats
                    ],
                    multi_select=False,
                )
            )

        self.settings_config = PluginSettings(
            key="Pocket TTS",
            label="Pocket TTS",
            icon="record_voice_over",
            grids=[
                SettingsGrid(
                    key="general",
                    label="General",
                    fields=[
                        ParagraphSetting(
                            key="info_text",
                            label=None,
                            type="paragraph",
                            readonly=False,
                            placeholder=None,
                            content='To use Pocket TTS, select it as your "TTS provider" in "Advanced" → "TTS Settings".',
                        ),
                    ],
                ),
            ],
        )

        self.model_providers = [
            ModelProviderDefinition(
                kind="tts",
                id="pocket-tts",
                label="PocketTTS (Local)",
                settings_config=[
                    SettingsGrid(
                        key="settings",
                        label="Settings",
                        fields=provider_fields + [
                            NumericalSetting(
                                key="onnx_threads",
                                label="CPU Threads",
                                type="number",
                                readonly=False,
                                placeholder=str(DEFAULT_ONNX_THREADS),
                                default_value=DEFAULT_ONNX_THREADS,
                                min_value=1,
                                max_value=max(1, os.cpu_count() or 1),
                                step=1,
                            ),
                            NumericalSetting(
                                key="num_steps",
                                label="Generation steps",
                                type="number",
                                readonly=False,
                                placeholder="2",
                                default_value=2,
                                min_value=1,
                                max_value=8,
                                step=1,
                            ),
                            ParagraphSetting(
                                key="max_tokens_help",
                                label=None,
                                type="paragraph",
                                readonly=False,
                                placeholder=None,
                                content=(
                                    "Pocket TTS follows the upstream chunking logic here: it first splits on "
                                    "sentence punctuation, then falls back to commas, semicolons, and colons if a "
                                    "segment is too long. Each inference pass is packed up to this token limit."
                                ),
                            ),
                            NumericalSetting(
                                key="max_tokens",
                                label="Max tokens per inference pass",
                                type="number",
                                readonly=False,
                                placeholder="50",
                                default_value=50,
                                min_value=1,
                                max_value=400,
                                step=1,
                            ),
                            NumericalSetting(
                                key="inter_pass_gap_ms",
                                label="Gap between passes (ms)",
                                type="number",
                                readonly=False,
                                placeholder="150",
                                default_value=150,
                                min_value=0,
                                max_value=2000,
                                step=25,
                            ),
                        ],
                    )
                ],
                voice_settings_config=default_voice_settings_config,
            )
        ]

    def _resolve_language_bundle(self, settings: dict[str, Any]) -> str:
        model_bundles = _discover_model_bundles(self.model_dir)
        language_bundle = str(settings.get("language_bundle", _default_model_bundle(model_bundles)))
        if language_bundle not in model_bundles:
            language_bundle = _default_model_bundle(model_bundles)
        return language_bundle

    def get_voice_settings_config(
        self,
        provider_id: str,
        settings: dict[str, Any],
    ) -> list[SettingsGrid]:
        if provider_id != "pocket-tts":
            return []
        language_bundle = self._resolve_language_bundle(settings)
        bundled_voices = _discover_bundled_voices(
            self.default_reference_audio_dir,
            model_dir=self.model_dir,
            language_bundle=language_bundle,
        )
        requested_default = str(settings.get("voice") or "").strip() or self.default_voice
        return _build_voice_settings_config(
            bundled_voices,
            requested_default,
            allow_custom_audio=_bundle_has_mimi_encoder(self.model_dir, language_bundle),
        )

    @override
    def migrate_settings(self, settings: dict[str, Any], from_version: int) -> None:
        _migrate_settings(settings, from_version)

    @override
    def create_model(self, provider_id: str, settings: dict[str, Any]) -> TTSModel:
        if provider_id == "pocket-tts":
            _apply_pending_migrations(settings)
            num_steps = int(settings.get("num_steps", 2))
            language_bundle = self._resolve_language_bundle(settings)
            model_formats = _discover_model_formats(self.model_dir, language_bundle)
            model_format = str(settings.get("model_format", model_formats[0] if model_formats else "mixed"))
            if model_format not in model_formats:
                model_format = model_formats[0] if model_formats else "mixed"
            inter_pass_gap_ms = int(
                settings.get("inter_pass_gap_ms", PocketTTSModel.DEFAULT_INTER_PASS_GAP_MS)
            )
            max_tokens = int(
                settings.get("max_tokens", PocketTTSModel.DEFAULT_MAX_TOKENS)
            )
            onnx_threads = int(settings.get("onnx_threads", DEFAULT_ONNX_THREADS))
            requested_voice = str(settings.get("voice") or "").strip() or self.default_voice
            return PocketTTSModel(
                plugin_dir=self.plugin_dir,
                model_dir=self.model_dir,
                default_voice=requested_voice,
                num_steps=num_steps,
                language_bundle=language_bundle,
                model_format=model_format,
                inter_pass_gap_ms=inter_pass_gap_ms,
                max_tokens=max_tokens,
                onnx_threads=onnx_threads,
            )

        raise ValueError(f"Unknown PocketTTS provider: {provider_id}")


if __name__ == "__main__":
    plugin_manifest = PluginManifest(
        name="Pocket TTS Plugin",
        version="0.0.21",
        author="COVAS:NEXT",
        description="Pocket TTS Plugin for COVAS:NEXT",
    )
    plugin = PocketTTSPlugin(plugin_manifest)
    try:
        plugin.create_model("pocket-tts", {})
        log("info", "Pocket TTS Plugin initialized successfully.")
    except Exception as exc:
        log("error", f"Failed to initialize Pocket TTS Plugin: {exc}")
