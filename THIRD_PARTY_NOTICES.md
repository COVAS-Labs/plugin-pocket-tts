# Third-Party Notices

This plugin redistributes third-party software and model assets. It is an independent project and is not affiliated with or endorsed by Kyutai or any upstream model or exporter authors.

## PocketTTS model assets

- Project: `kyutai/pocket-tts`
- Role: Upstream TTS model whose weights are redistributed in converted ONNX form
- License: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)
- Source model card: https://huggingface.co/kyutai/pocket-tts
- Project page: https://github.com/kyutai-labs/pocket-tts

Attribution:

- Authors: Manu Orsini, Simon Rouard, Gabriel De Marmiesse, Václav Volhejn, Neil Zeghidour, Alexandre Défossez (Kyutai)
- Default bundled model provenance: `languages/english_2026-10_wer_rl/model.safetensors` (revision `64d365c78d353ddeadadf12dd2a2baaeeb7ae602`)

Modifications made to upstream weights (CC-BY-4.0 notice of changes):

- Converted from PyTorch safetensors to ONNX graphs with fp16 split KV caches and a 250-position circular Mimi decoder KV cache.
- Applied dynamic INT8 quantization to MatMul weights in the autoregressive backbone (`flow_lm_main_int8.onnx`), while keeping `flow_lm_flow.onnx`, `mimi_decoder.onnx`, `mimi_encoder.onnx`, and `text_conditioner.onnx` in FP32 by default (optional compact INT8 bundles also quantize flow, decoder, encoder, or text conditioner weights).

### Prohibited use and voice-cloning consent (from Kyutai's model card)

Use of Pocket TTS models must comply with all applicable laws and regulations and must not result in, involve, or facilitate any illegal, harmful, deceptive, fraudulent, or unauthorized activity. Prohibited uses include, without limitation:

- Voice impersonation or voice cloning without explicit and lawful consent.
- Misinformation, disinformation, or deception (including fake news, fraudulent calls, or presenting generated content as genuine recordings of real people or events).
- Generation of unlawful, harmful, libelous, abusive, harassing, discriminatory, hateful, or privacy-invasive content.

## ONNX model conversion sources and exporters

### stephvax/pocket-tts-onnx and VolgaGerm/PocketTTS.cpp

- ONNX bundles: `stephvax/pocket-tts-onnx` (https://huggingface.co/stephvax/pocket-tts-onnx)
- Role: Source of the bundled `english_2026-10_wer_rl` ONNX bundle and optional `english_2026-10`, `french`, `french_24l`, `german_24l`, `italian_24l`, `portuguese_24l`, and `spanish_24l` bundles
- Model weight license: CC-BY-4.0 (derived from `kyutai/pocket-tts`)
- Exporter tooling: `VolgaGerm/PocketTTS.cpp` (https://github.com/VolgaGerm/PocketTTS.cpp) — License: MIT

### btxev3/pocket-tts-onnx (optional additional bundles)

- ONNX bundles: `btxev3/pocket-tts-onnx` (https://huggingface.co/btxev3/pocket-tts-onnx)
- Role: Optional download source for 6-layer `dutch`, `german`, `italian`, `portuguese`, and `spanish` bundles as well as compact English models (`english_18m_refl_2026-10`, `english_7m_refl_2026-10`, `english_2m_refl_2026-10`)
- Model weight license: CC-BY-4.0 (derived from `kyutai/pocket-tts`; any community-trained language models manually downloaded from that repository remain under their respective authors' CC-BY-4.0 licenses)

## PocketTTS ONNX runtime helper

- Project: `KevinAHM/pocket-tts-onnx`
- Role: Base implementation for the vendored ONNX Runtime inference helper (`vendor/pocket_tts_onnx.py`)
- License: Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0)
- Source: https://huggingface.co/KevinAHM/pocket-tts-onnx
- Modifications: Adapted for COVAS:NEXT streaming/chunking, schema v2 session-introspected fp16 KV-cache graphs, schema v3 drifting/pointwise flow heads, mixed-precision loading, and upstream text-normalization/default-temperature bundle metadata.

## Bundled Python dependencies

### num2words

- Project: `savoirfairelinux/num2words`
- Role: Localized cardinal and ordinal number-to-words conversion for text normalization
- License: LGPL-2.1-only
- Source: https://github.com/savoirfairelinux/num2words

### ONNX Runtime

- Project: `microsoft/onnxruntime`
- Role: ONNX execution backend redistributed in the packaged Python dependencies
- License: MIT
- Source: https://github.com/microsoft/onnxruntime

### NumPy

- Project: `numpy/numpy`
- Role: Numerical array processing redistributed in the packaged Python dependencies
- License: BSD-3-Clause
- Source: https://github.com/numpy/numpy

### SentencePiece

- Project: `google/sentencepiece`
- Role: Subword tokenizer runtime redistributed in the packaged Python dependencies
- License: Apache-2.0
- Source: https://github.com/google/sentencepiece

### samplerate

- Project: `tuxu/python-samplerate` (wrapping `libsndfile/libsamplerate`)
- Role: Reference audio resampling backend redistributed in the packaged Python dependencies
- License: MIT (`python-samplerate`) / BSD-2-Clause (`libsamplerate`)
- Source: https://github.com/tuxu/python-samplerate

### soundfile

- Project: `bastibe/python-soundfile` (dynamically linking `libsndfile`)
- Role: Reference audio loading backend redistributed in the packaged Python dependencies
- License: BSD-3-Clause (`soundfile`) / LGPL-2.1-or-later (`libsndfile`, dynamically linked)
- Source: https://github.com/bastibe/python-soundfile

## Bundled reference voice assets

- File: `assets/voices/selfie.wav`
- Source: https://huggingface.co/kyutai/tts-voices/blob/main/voice-donations/Selfie.wav
- License: CC0-1.0 (https://huggingface.co/kyutai/tts-voices)
