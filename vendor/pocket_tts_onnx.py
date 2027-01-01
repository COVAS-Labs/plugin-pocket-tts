"""PocketTTS ONNX runtime with plugin-controlled chunking.

Derived from KevinAHM/pocket-tts-onnx (Apache-2.0) and modified for COVAS:NEXT
to support schema v1 (KevinAHM), schema v2 (VolgaGerm/PocketTTS.cpp / stephvax),
and schema v3 (btxev3) ONNX bundles, including mixed-precision graphs, fp16 KV
caches, upstream text normalization, and drifting/pointwise flow heads.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import wave
from pathlib import Path
from typing import Generator, Optional, Union

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

try:
    from .text_normalize import normalize_text_for_tts
except ImportError:
    from text_normalize import normalize_text_for_tts

try:
    import soundfile as sf

    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False

try:
    import samplerate

    HAS_SAMPLERATE = True
except ImportError:
    HAS_SAMPLERATE = False


_ORT_TYPE_TO_DTYPE = {
    "tensor(float)": "float32",
    "tensor(float16)": "float16",
    "tensor(int64)": "int64",
    "tensor(bool)": "bool",
}


_TERMINAL_PUNCTUATION = ".!?\u2026"
_WEAK_PUNCTUATION = ",;:-\u2013\u2014"
_CLOSERS = "\"'\u201d\u2019)]\u00bb"
_OPENERS = "\"'\u201c\u2018([\u00ab"


def _ensure_terminal_punctuation(text: str) -> str:
    """Match upstream Pocket TTS terminal punctuation normalization."""
    core = text.rstrip(_CLOSERS + " ")
    closers = text[len(core) :].strip()
    if not core or core[-1] in _TERMINAL_PUNCTUATION:
        return text
    if core[-1] in _WEAK_PUNCTUATION:
        core = core.rstrip(_WEAK_PUNCTUATION + " ")
        ends_sentence = core.rstrip(_CLOSERS).endswith(tuple(_TERMINAL_PUNCTUATION))
        period = "" if ends_sentence else "."
        return core + period + closers
    return text + "."


class PocketTTSOnnx:
    DEFAULT_LANGUAGE = "english_2026-10_wer_rl"
    FALLBACK_TEMPERATURE = 0.7
    VALID_PRECISIONS = ("mixed", "int8", "fp32")
    VOICE_VECTOR_EXTENSIONS = (".npy",)
    TOKENS_PER_SECOND_ESTIMATE = 3.0
    GEN_SECONDS_PADDING = 2.0
    MAX_VOICE_SECONDS = 15.0

    def __init__(
        self,
        models_dir: str,
        language: str = DEFAULT_LANGUAGE,
        tokenizer_path: Optional[str] = None,
        precision: str = "mixed",
        device: str = "auto",
        temperature: Optional[float] = None,
        lsd_steps: int = 2,
        num_threads: int = min(4, max(1, (os.cpu_count() or 1) // 2)),
    ):
        if precision not in self.VALID_PRECISIONS:
            raise ValueError(f"precision must be one of {self.VALID_PRECISIONS}, got '{precision}'")
        if lsd_steps < 1:
            raise ValueError("lsd_steps must be at least 1")

        self.models_root = Path(models_dir)
        self.language = self._normalize_language(language)
        self.bundle_dir = self._resolve_bundle_dir(self.models_root, self.language)
        self.metadata = self._load_metadata(self.bundle_dir)

        self.precision = precision
        if temperature is not None:
            self.temperature = float(temperature)
        elif self.metadata.get("default_temperature") is not None:
            self.temperature = float(self.metadata["default_temperature"])
        else:
            self.temperature = self.FALLBACK_TEMPERATURE
        self.lsd_steps = int(lsd_steps)
        self.num_threads = max(1, int(num_threads))
        self.providers = self._get_providers(device)

        self.sample_rate = int(self.metadata["sample_rate"])
        self.frame_rate = float(self.metadata["frame_rate"])
        self.samples_per_frame = int(self.metadata["samples_per_frame"])
        self.frame_duration = self.samples_per_frame / self.sample_rate
        self.latent_dim = int(self.metadata["latent_dim"])
        self.conditioning_dim = int(self.metadata["conditioning_dim"])
        self.flow_type = str(self.metadata.get("flow_type") or "lsd").lower()
        self.eos_threshold = float(self.metadata.get("eos_threshold", -4.0))
        self.min_frames_before_eos = max(0, int(self.metadata.get("min_frames_before_eos", 0)))
        self.pad_with_spaces_for_short_inputs = bool(
            self.metadata.get("pad_with_spaces_for_short_inputs", False)
        )
        self.remove_semicolons = bool(self.metadata.get("remove_semicolons", False))
        self.capitalize_first_letter = bool(self.metadata.get("capitalize_first_letter", True))
        self.append_terminal_punctuation = bool(
            self.metadata.get("append_terminal_punctuation", True)
        )
        raw_replacements = self.metadata.get("replace_characters")
        self.replace_characters: dict[str, str] = (
            {str(k): str(v) for k, v in raw_replacements.items()}
            if isinstance(raw_replacements, dict)
            else {}
        )
        self.model_recommended_frames_after_eos = self.metadata.get(
            "model_recommended_frames_after_eos"
        )
        self.insert_bos_before_voice = bool(self.metadata.get("insert_bos_before_voice", False))

        tokenizer_file = tokenizer_path or str(self.bundle_dir / self.metadata["tokenizer_file"])
        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.Load(tokenizer_file)

        self.bos_before_voice = None
        bos_file = self.metadata.get("bos_before_voice_file")
        if bos_file:
            self.bos_before_voice = np.load(self.bundle_dir / bos_file).astype(np.float32)

        self._mimi_encoder: Optional[ort.InferenceSession] = None
        self._mimi_encoder_input_name: Optional[str] = None
        self._mimi_encoder_lock = threading.Lock()
        self._load_models()
        self.flow_state_manifest = (
            self.metadata.get("flow_lm_state_manifest")
            or self._infer_state_manifest(self.flow_lm_main)
        )
        self.mimi_state_manifest = (
            self.metadata.get("mimi_state_manifest")
            or self._infer_state_manifest(self.mimi_decoder)
        )

        self._precompute_flow_buffers()
        self._voice_cache: dict[str, np.ndarray] = {}
        self._voice_state_cache: dict[str, dict[str, np.ndarray]] = {}
        self._voice_cache_lock = threading.Lock()

    @staticmethod
    def _normalize_language(language: str) -> str:
        if language == "english":
            return PocketTTSOnnx.DEFAULT_LANGUAGE
        return language.replace("_2026_", "_2026-")

    @staticmethod
    def _resolve_bundle_dir(models_root: Path, language: str) -> Path:
        candidate = models_root / language
        if candidate.is_dir():
            return candidate
        if (models_root / "bundle.json").exists():
            return models_root
        raise FileNotFoundError(
            f"Could not find ONNX bundle for '{language}' under {models_root}."
        )

    @staticmethod
    def _load_metadata(bundle_dir: Path) -> dict:
        metadata_path = bundle_dir / "bundle.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing bundle metadata: {metadata_path}")
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    def _get_providers(self, device: str) -> list[str]:
        if device == "cpu":
            return ["CPUExecutionProvider"]
        if device == "cuda":
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _make_session_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        return opts

    def _shared_model_file(self, stem: str) -> str:
        fp32 = self.bundle_dir / f"{stem}.onnx"
        if fp32.exists():
            return fp32.name
        quantized = self.bundle_dir / f"{stem}_int8.onnx"
        if quantized.exists():
            return quantized.name
        raise FileNotFoundError(f"Missing ONNX file for {stem} in {self.bundle_dir}")

    def _model_file(self, stem: str) -> str:
        if self.precision == "mixed":
            prefer_int8 = stem == "flow_lm_main"
        elif self.precision == "int8":
            prefer_int8 = True
        else:
            prefer_int8 = False

        if prefer_int8:
            quantized = self.bundle_dir / f"{stem}_int8.onnx"
            if quantized.exists():
                return quantized.name
            fp32 = self.bundle_dir / f"{stem}.onnx"
            if fp32.exists():
                return fp32.name
        else:
            fp32 = self.bundle_dir / f"{stem}.onnx"
            if fp32.exists():
                return fp32.name
            if self.precision == "mixed":
                quantized = self.bundle_dir / f"{stem}_int8.onnx"
                if quantized.exists():
                    return quantized.name

        raise FileNotFoundError(
            f"Missing ONNX file for {stem} (precision={self.precision}) in {self.bundle_dir}"
        )

    def has_mimi_encoder(self) -> bool:
        return (self.bundle_dir / "mimi_encoder.onnx").exists() or (
            self.bundle_dir / "mimi_encoder_int8.onnx"
        ).exists()

    @property
    def mimi_encoder(self) -> ort.InferenceSession:
        """Lazily load mimi_encoder only when encoding raw audio references."""
        if self._mimi_encoder is not None:
            return self._mimi_encoder
        with self._mimi_encoder_lock:
            if self._mimi_encoder is not None:
                return self._mimi_encoder
            opts = self._make_session_options()
            encoder = ort.InferenceSession(
                str(self.bundle_dir / self._shared_model_file("mimi_encoder")),
                sess_options=opts,
                providers=self.providers,
            )
            self._mimi_encoder_input_name = encoder.get_inputs()[0].name
            self._mimi_encoder = encoder
            return encoder

    def _load_models(self) -> None:
        opts = self._make_session_options()
        self.text_conditioner = ort.InferenceSession(
            str(self.bundle_dir / self._shared_model_file("text_conditioner")),
            sess_options=opts,
            providers=self.providers,
        )
        self.flow_lm_main = ort.InferenceSession(
            str(self.bundle_dir / self._model_file("flow_lm_main")),
            sess_options=opts,
            providers=self.providers,
        )
        self.flow_lm_flow = ort.InferenceSession(
            str(self.bundle_dir / self._model_file("flow_lm_flow")),
            sess_options=opts,
            providers=self.providers,
        )
        self.mimi_decoder = ort.InferenceSession(
            str(self.bundle_dir / self._model_file("mimi_decoder")),
            sess_options=opts,
            providers=self.providers,
        )

        self._text_conditioner_input_name = self.text_conditioner.get_inputs()[0].name
        self._mimi_decoder_input_name = self.mimi_decoder.get_inputs()[0].name

        flow_inputs = {inp.name: inp for inp in self.flow_lm_flow.get_inputs()}
        self._flow_uses_time = "s" in flow_inputs and "t" in flow_inputs
        c_input = flow_inputs.get("c")
        self._flow_c_rank = len(c_input.shape) if c_input is not None else 2
        flow_out_name = self.flow_lm_flow.get_outputs()[0].name
        self._flow_outputs_latent = (not self._flow_uses_time) and (
            flow_out_name == "latent" or self.flow_type == "drifting"
        )

    @staticmethod
    def _infer_state_manifest(session: ort.InferenceSession) -> list[dict]:
        """Derive state manifest from session inputs/outputs for schema v2 bundles."""
        output_index_by_name = {
            out.name: idx for idx, out in enumerate(session.get_outputs())
        }
        out_state_indices = [
            idx
            for idx, out in enumerate(session.get_outputs())
            if out.name.startswith("out_state_")
        ]

        manifest = []
        state_idx = 0
        for inp in session.get_inputs():
            if not inp.name.startswith("state_"):
                continue
            dtype = _ORT_TYPE_TO_DTYPE.get(inp.type)
            if dtype is None:
                raise ValueError(f"Unsupported ONNX state dtype '{inp.type}' for '{inp.name}'")
            shape = [
                int(dim) if isinstance(dim, int) and dim > 0 else 0
                for dim in inp.shape
            ]
            expected_out_name = f"out_{inp.name}"
            if expected_out_name in output_index_by_name:
                output_index = output_index_by_name[expected_out_name]
            elif state_idx < len(out_state_indices):
                output_index = out_state_indices[state_idx]
            else:
                raise ValueError(f"No matching output state found for '{inp.name}'")

            manifest.append(
                {
                    "index": state_idx,
                    "input_name": inp.name,
                    "output_name": expected_out_name,
                    "output_index": output_index,
                    "dtype": dtype,
                    "shape": shape,
                    "fill": "zeros",
                }
            )
            state_idx += 1

        return manifest

    def _precompute_flow_buffers(self) -> None:
        dt = 1.0 / self.lsd_steps
        self._st_buffers = []
        for index in range(self.lsd_steps):
            start = index / self.lsd_steps
            end = start + dt
            self._st_buffers.append(
                (
                    np.array([[start]], dtype=np.float32),
                    np.array([[end]], dtype=np.float32),
                )
            )

    @staticmethod
    def _numpy_dtype(dtype: str):
        return {
            "float32": np.float32,
            "float16": np.float16,
            "int64": np.int64,
            "bool": np.bool_,
        }[dtype]

    def _make_filled_array(self, shape: list[int], dtype, fill: str) -> np.ndarray:
        if fill == "nan":
            return np.full(shape, np.nan, dtype=dtype)
        if fill == "ones":
            return np.ones(shape, dtype=dtype)
        if fill == "empty":
            return np.empty(shape, dtype=dtype)
        return np.zeros(shape, dtype=dtype)

    def _init_state(self, manifest: list[dict]) -> dict[str, np.ndarray]:
        state = {}
        for entry in manifest:
            dtype = self._numpy_dtype(entry["dtype"])
            state[entry["input_name"]] = self._make_filled_array(
                entry["shape"], dtype=dtype, fill=entry["fill"]
            )
        return state

    @staticmethod
    def _clone_state(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {key: value.copy() for key, value in state.items()}

    def _update_state_from_outputs(
        self,
        state: dict[str, np.ndarray],
        result: list[np.ndarray],
        manifest: list[dict],
        output_offset: int,
    ) -> None:
        for entry in manifest:
            output_index = entry.get("output_index")
            if output_index is None:
                output_index = output_offset + entry["index"]
            state[entry["input_name"]] = result[output_index]

    def _load_audio(self, path: Union[str, Path]) -> np.ndarray:
        audio_path = Path(path)
        if HAS_SOUNDFILE:
            audio, sample_rate = sf.read(str(audio_path), dtype="float32")
            if np.asarray(audio).ndim == 2:
                audio = np.asarray(audio, dtype=np.float32).mean(axis=1)
            else:
                audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        elif audio_path.suffix.lower() == ".wav":
            with wave.open(str(audio_path), "rb") as wav_file:
                sample_rate = wav_file.getframerate()
                raw_data = wav_file.readframes(-1)
                audio = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            raise ImportError("soundfile is required for non-WAV voice cloning inputs")

        if sample_rate != self.sample_rate:
            if not HAS_SAMPLERATE:
                raise ImportError("samplerate is required when voice inputs need resampling")
            ratio = float(self.sample_rate) / float(sample_rate)
            audio = samplerate.resample(audio, ratio, "sinc_best").astype(np.float32)

        max_samples = int(round(self.sample_rate * self.MAX_VOICE_SECONDS))
        if max_samples > 0 and audio.size > max_samples:
            audio = audio[:max_samples]

        return audio.reshape(1, 1, -1)

    def load_voice_vector(self, vector_path: Union[str, Path]) -> np.ndarray:
        path = Path(vector_path)
        embeddings = np.load(str(path), allow_pickle=False)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 2:
            embeddings = embeddings[None, :, :]
        elif embeddings.ndim != 3 or embeddings.shape[0] != 1:
            raise ValueError(
                f"Voice vector '{path}' has unsupported shape {embeddings.shape}; "
                f"expected (frames, {self.conditioning_dim}) or (1, frames, {self.conditioning_dim})"
            )
        if embeddings.shape[1] == 0:
            raise ValueError(f"Voice vector '{path}' is empty (0 frames)")
        if embeddings.shape[2] != self.conditioning_dim:
            raise ValueError(
                f"Voice vector '{path}' has conditioning_dim {embeddings.shape[2]}, "
                f"expected {self.conditioning_dim} for bundle '{self.language}'"
            )
        if not np.all(np.isfinite(embeddings)):
            raise ValueError(f"Voice vector '{path}' contains non-finite values")
        return embeddings

    def encode_voice(self, audio_path: Union[str, Path]) -> np.ndarray:
        audio = self._load_audio(audio_path)
        encoder = self.mimi_encoder
        embeddings = encoder.run(None, {self._mimi_encoder_input_name: audio})[0]
        while embeddings.ndim > 3:
            embeddings = embeddings.squeeze(0)
        if embeddings.ndim < 3:
            embeddings = embeddings[None]
        return embeddings.astype(np.float32, copy=False)

    def _prepare_voice_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        prepared = np.asarray(embeddings, dtype=np.float32)
        while prepared.ndim > 3:
            prepared = prepared.squeeze(0)
        if prepared.ndim < 3:
            prepared = prepared.reshape(1, -1, prepared.shape[-1])
        if prepared.shape[-1] != self.conditioning_dim:
            raise ValueError(
                f"Voice embeddings have conditioning_dim {prepared.shape[-1]}, "
                f"expected {self.conditioning_dim} for bundle '{self.language}'"
            )
        if self.insert_bos_before_voice and self.bos_before_voice is not None:
            prepared = np.concatenate([self.bos_before_voice, prepared], axis=1)
        return prepared

    def _condition_with_voice_embeddings(self, embeddings: np.ndarray) -> dict[str, np.ndarray]:
        voice_embeddings = self._prepare_voice_embeddings(embeddings)
        state = self._init_state(self.flow_state_manifest)
        empty_seq = np.zeros((1, 0, self.latent_dim), dtype=np.float32)
        result = self.flow_lm_main.run(
            None,
            {"sequence": empty_seq, "text_embeddings": voice_embeddings, **state},
        )
        self._update_state_from_outputs(state, result, self.flow_state_manifest, output_offset=2)
        return state

    def prepare_voice_state(
        self,
        voice: Union[str, Path, np.ndarray],
        cache_key: Optional[str] = None,
    ) -> dict[str, np.ndarray]:
        if isinstance(voice, np.ndarray):
            return self._condition_with_voice_embeddings(voice)

        voice_key = cache_key or str(voice)
        with self._voice_cache_lock:
            cached_state = self._voice_state_cache.get(voice_key)
            if cached_state is not None:
                return self._clone_state(cached_state)
            cached_embeddings = self._voice_cache.get(voice_key)

        if cached_embeddings is None:
            voice_path = Path(voice)
            if not voice_path.exists():
                raise ValueError(f"Voice '{voice}' not found")
            if voice_path.suffix.lower() in self.VOICE_VECTOR_EXTENSIONS:
                cached_embeddings = self.load_voice_vector(voice_path)
            else:
                cached_embeddings = self.encode_voice(voice_path)
            with self._voice_cache_lock:
                self._voice_cache[voice_key] = cached_embeddings

        state = self._condition_with_voice_embeddings(cached_embeddings)
        with self._voice_cache_lock:
            self._voice_state_cache[voice_key] = self._clone_state(state)
        return state

    def has_cached_voice_state(self, cache_key: str) -> bool:
        with self._voice_cache_lock:
            return cache_key in self._voice_state_cache

    def _prepare_text_prompt(self, text: str) -> tuple[str, int]:
        prepared = " ".join(text.strip().split())
        if not prepared:
            raise ValueError("Text cannot be empty")
        if self.replace_characters:
            table = str.maketrans(self.replace_characters)
            parts = re.split(r"(?<=\.)(?=[,;:])", prepared)
            parts = [re.sub(r"([.!?\u2026])\s*[,;:]", r"\1", part.translate(table)) for part in parts]
            prepared = " ".join("".join(parts).split())
        if not prepared:
            raise ValueError("Text cannot be empty")
        if self.remove_semicolons:
            prepared = prepared.replace(";", ",")
        prepared = normalize_text_for_tts(prepared, language=self.language)
        prepared = " ".join(prepared.strip().split())
        if not prepared:
            raise ValueError("Text cannot be empty")

        word_count = len(prepared.split())
        frames_after_eos_guess = 3 if word_count <= 4 else 1

        if self.capitalize_first_letter:
            start = len(prepared) - len(prepared.lstrip(_OPENERS))
            if start < len(prepared) and not prepared[start].isupper():
                prepared = prepared[:start] + prepared[start].upper() + prepared[start + 1 :]
        if self.append_terminal_punctuation:
            prepared = _ensure_terminal_punctuation(prepared)
        if self.pad_with_spaces_for_short_inputs and word_count < 5:
            prepared = " " * 8 + prepared
        return prepared, frames_after_eos_guess

    def _tokenize(self, text: str) -> np.ndarray:
        prepared, _ = self._prepare_text_prompt(text)
        token_ids = self.tokenizer.Encode(prepared)
        return np.asarray(token_ids, dtype=np.int64).reshape(1, -1)

    def _estimate_max_gen_len(self, token_count: int) -> int:
        gen_len_sec = token_count / self.TOKENS_PER_SECOND_ESTIMATE + self.GEN_SECONDS_PADDING
        return int(np.ceil(gen_len_sec * self.frame_rate))

    def _run_flow_lm(
        self,
        initial_state: dict[str, np.ndarray],
        text_ids: np.ndarray,
        max_frames: Optional[int],
        frames_after_eos: int,
        temperature: Optional[float] = None,
    ) -> Generator[np.ndarray, None, None]:
        state = self._clone_state(initial_state)
        effective_temperature = self.temperature if temperature is None else max(0.0, float(temperature))
        text_embeddings = self.text_conditioner.run(
            None,
            {self._text_conditioner_input_name: text_ids},
        )[0]
        if text_embeddings.ndim == 2:
            text_embeddings = text_embeddings[None]

        empty_seq = np.zeros((1, 0, self.latent_dim), dtype=np.float32)
        empty_text = np.zeros((1, 0, self.conditioning_dim), dtype=np.float32)

        result = self.flow_lm_main.run(
            None,
            {"sequence": empty_seq, "text_embeddings": text_embeddings, **state},
        )
        self._update_state_from_outputs(state, result, self.flow_state_manifest, output_offset=2)

        current = np.full((1, 1, self.latent_dim), np.nan, dtype=np.float32)
        eos_step = None
        frame_limit = max_frames or self._estimate_max_gen_len(text_ids.shape[1])
        dt = 1.0 / self.lsd_steps

        for step in range(frame_limit):
            result = self.flow_lm_main.run(
                None,
                {"sequence": current, "text_embeddings": empty_text, **state},
            )
            conditioning = result[0]
            eos_logit = result[1]
            self._update_state_from_outputs(state, result, self.flow_state_manifest, output_offset=2)

            eos_value = float(np.asarray(eos_logit).reshape(-1)[0])
            if step >= self.min_frames_before_eos and eos_value > self.eos_threshold and eos_step is None:
                eos_step = step
            if eos_step is not None and step >= eos_step + frames_after_eos:
                break

            if effective_temperature > 0:
                std = np.sqrt(effective_temperature)
                sample = np.random.normal(0.0, std, (1, self.latent_dim)).astype(np.float32)
            else:
                sample = np.zeros((1, self.latent_dim), dtype=np.float32)

            if self._flow_c_rank == 1:
                cond = np.asarray(conditioning, dtype=np.float32).reshape(-1)
            else:
                cond = np.asarray(conditioning, dtype=np.float32).reshape(1, -1)

            if self._flow_uses_time:
                for start, end in self._st_buffers:
                    flow = self.flow_lm_flow.run(
                        None,
                        {"c": cond, "s": start, "t": end, "x": sample},
                    )[0]
                    sample = sample + flow * dt
            else:
                flow_out = self.flow_lm_flow.run(
                    None,
                    {"c": cond, "x": sample},
                )[0]
                if self._flow_outputs_latent:
                    sample = flow_out
                else:
                    sample = sample + flow_out

            latent = sample.reshape(1, 1, self.latent_dim)
            yield latent
            current = latent

    def decode_latents(self, latents: np.ndarray, chunk_size: int = 15) -> np.ndarray:
        state = self._init_state(self.mimi_state_manifest)
        audio_chunks = []
        for index in range(0, latents.shape[1], chunk_size):
            chunk = latents[:, index : index + chunk_size, :]
            result = self.mimi_decoder.run(
                None,
                {self._mimi_decoder_input_name: chunk, **state},
            )
            audio_chunks.append(result[0].reshape(-1))
            self._update_state_from_outputs(state, result, self.mimi_state_manifest, output_offset=1)
        if not audio_chunks:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(audio_chunks)

    def _decode_worker(
        self,
        latent_queue,
        audio_chunks: list[np.ndarray],
        decode_chunk_size: int = 12,
    ) -> None:
        mimi_state = self._init_state(self.mimi_state_manifest)
        buffered = []
        decoded = 0

        while True:
            item = latent_queue.get()
            if item is None:
                break
            buffered.append(item)

            if len(buffered) - decoded >= decode_chunk_size:
                chunk = np.concatenate(buffered[decoded : decoded + decode_chunk_size], axis=1)
                result = self.mimi_decoder.run(
                    None,
                    {self._mimi_decoder_input_name: chunk, **mimi_state},
                )
                audio_chunks.append(result[0].reshape(-1))
                self._update_state_from_outputs(
                    mimi_state,
                    result,
                    self.mimi_state_manifest,
                    output_offset=1,
                )
                decoded += decode_chunk_size

        if decoded < len(buffered):
            chunk = np.concatenate(buffered[decoded:], axis=1)
            result = self.mimi_decoder.run(
                None,
                {self._mimi_decoder_input_name: chunk, **mimi_state},
            )
            audio_chunks.append(result[0].reshape(-1))

    def generate(
        self,
        text: str,
        voice: Union[str, Path, np.ndarray],
        max_frames: Optional[int] = None,
        frames_after_eos: Optional[int] = None,
        temperature: Optional[float] = None,
        voice_cache_key: Optional[str] = None,
    ) -> np.ndarray:
        base_state = self.prepare_voice_state(voice, cache_key=voice_cache_key)
        _, guess = self._prepare_text_prompt(text)
        effective_frames = (
            frames_after_eos
            if frames_after_eos is not None
            else (self.model_recommended_frames_after_eos or (guess + 2))
        )
        text_ids = self._tokenize(text)

        import queue

        latent_queue = queue.Queue()
        audio_chunks: list[np.ndarray] = []
        decoder = threading.Thread(
            target=self._decode_worker,
            args=(latent_queue, audio_chunks),
            daemon=True,
        )
        decoder.start()

        for latent in self._run_flow_lm(
            base_state,
            text_ids,
            max_frames,
            effective_frames,
            temperature=temperature,
        ):
            latent_queue.put(latent)
        latent_queue.put(None)
        decoder.join()

        if not audio_chunks:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(audio_chunks)

    def stream(
        self,
        text: str,
        voice: Union[str, Path, np.ndarray],
        max_frames: Optional[int] = None,
        frames_after_eos: Optional[int] = None,
        first_chunk_frames: int = 2,
        target_buffer_sec: float = 0.2,
        max_chunk_frames: int = 15,
        decode_chunk_frames: Optional[int] = None,
        temperature: Optional[float] = None,
        voice_cache_key: Optional[str] = None,
    ) -> Generator[np.ndarray, None, None]:
        base_state = self.prepare_voice_state(voice, cache_key=voice_cache_key)
        _, guess = self._prepare_text_prompt(text)
        effective_frames = (
            frames_after_eos
            if frames_after_eos is not None
            else (self.model_recommended_frames_after_eos or (guess + 2))
        )
        text_ids = self._tokenize(text)

        mimi_state = self._init_state(self.mimi_state_manifest)
        generated_latents = []
        decoded_frames = 0
        playback_start_time = None
        start_time = time.time()
        fixed_chunk_frames = (
            max(1, int(decode_chunk_frames))
            if decode_chunk_frames is not None
            else None
        )

        for latent in self._run_flow_lm(
            base_state,
            text_ids,
            max_frames,
            effective_frames,
            temperature=temperature,
        ):
            generated_latents.append(latent)
            pending = len(generated_latents) - decoded_frames
            chunk_size = 0

            if fixed_chunk_frames is not None:
                if pending >= fixed_chunk_frames:
                    chunk_size = fixed_chunk_frames
            elif playback_start_time is None:
                if pending >= first_chunk_frames:
                    chunk_size = first_chunk_frames
            else:
                elapsed = time.time() - start_time
                audio_decoded_sec = decoded_frames * self.frame_duration
                playback_elapsed = elapsed - playback_start_time
                buffer_sec = audio_decoded_sec - playback_elapsed

                if buffer_sec < target_buffer_sec and pending >= 1:
                    chunk_size = min(pending, 3)
                elif pending >= max_chunk_frames:
                    chunk_size = max_chunk_frames

            if chunk_size > 0:
                latents_chunk = np.concatenate(
                    generated_latents[decoded_frames : decoded_frames + chunk_size],
                    axis=1,
                )
                result = self.mimi_decoder.run(
                    None,
                    {self._mimi_decoder_input_name: latents_chunk, **mimi_state},
                )
                self._update_state_from_outputs(
                    mimi_state,
                    result,
                    self.mimi_state_manifest,
                    output_offset=1,
                )
                decoded_frames += chunk_size
                if playback_start_time is None:
                    playback_start_time = time.time() - start_time
                yield result[0].reshape(-1)

        if decoded_frames < len(generated_latents):
            latents_chunk = np.concatenate(generated_latents[decoded_frames:], axis=1)
            result = self.mimi_decoder.run(
                None,
                {self._mimi_decoder_input_name: latents_chunk, **mimi_state},
            )
            yield result[0].reshape(-1)

    def __repr__(self) -> str:
        return (
            f"PocketTTSOnnx(language={self.language!r}, device={self.device!r}, "
            f"precision={self.precision!r}, temperature={self.temperature}, "
            f"lsd_steps={self.lsd_steps}, sample_rate={self.sample_rate})"
        )

    @property
    def device(self) -> str:
        if "CUDAExecutionProvider" in self.providers:
            return "cuda"
        return "cpu"
