#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_DIR="$PLUGIN_DIR/model"
MODEL_BUNDLE="${MODEL_BUNDLE:-english_2026-10_wer_rl}"
MODEL_PRECISION="${MODEL_PRECISION:-mixed}"
MODEL_BUNDLE_DIR="$MODEL_DIR/$MODEL_BUNDLE"
VOICE_DIR="$PLUGIN_DIR/assets/voices"
TMP_DIR="$PLUGIN_DIR/.tmp/pocket-tts"
DEFAULT_VOICE_URL="https://huggingface.co/kyutai/tts-voices/resolve/main/voice-donations/Selfie.wav"

case "$MODEL_BUNDLE" in
    ""|.*|*/*|*\\*|*[!A-Za-z0-9_-]*)
        echo "Invalid model bundle name: $MODEL_BUNDLE" >&2
        exit 1
        ;;
esac

case "$MODEL_PRECISION" in
    mixed|int8|fp32)
        ;;
    *)
        echo "Invalid MODEL_PRECISION '$MODEL_PRECISION' (expected: mixed, int8, or fp32)" >&2
        exit 1
        ;;
esac

case "$MODEL_BUNDLE" in
    english_2026-10_wer_rl|english_2026-10|french|french_24l|german_24l|italian_24l|portuguese_24l|spanish_24l)
        MODEL_BASE_URL="https://huggingface.co/stephvax/pocket-tts-onnx/resolve/main/onnx/$MODEL_BUNDLE"
        if [ "$MODEL_PRECISION" = "int8" ]; then
            bundle_files=(
                "bundle.json"
                "tokenizer.model"
                "bos_before_voice.npy"
                "flow_lm_main_int8.onnx"
                "flow_lm_flow_int8.onnx"
                "mimi_decoder_int8.onnx"
                "mimi_encoder.onnx"
                "text_conditioner.onnx"
            )
        else
            bundle_files=(
                "bundle.json"
                "tokenizer.model"
                "bos_before_voice.npy"
                "flow_lm_main_int8.onnx"
                "flow_lm_flow.onnx"
                "mimi_decoder.onnx"
                "mimi_encoder.onnx"
                "text_conditioner.onnx"
            )
        fi
        ;;
    dutch|german|italian|portuguese|spanish)
        MODEL_BASE_URL="https://huggingface.co/btxev3/pocket-tts-onnx/resolve/main/$MODEL_BUNDLE"
        bundle_files=(
            "bundle.json"
            "tokenizer.model"
            "bos_before_voice.npy"
            "flow_lm_main_int8.onnx"
            "flow_lm_flow_int8.onnx"
            "mimi_decoder_int8.onnx"
            "mimi_encoder_int8.onnx"
            "text_conditioner_int8.onnx"
        )
        ;;
    english_18m_refl_2026-10|english_7m_refl_2026-10)
        MODEL_BASE_URL="https://huggingface.co/btxev3/pocket-tts-onnx/resolve/main/$MODEL_BUNDLE"
        if [ "$MODEL_PRECISION" = "fp32" ]; then
            bundle_files=(
                "bundle.json"
                "tokenizer.model"
                "bos_before_voice.npy"
                "flow_lm_main.onnx"
                "flow_lm_flow.onnx"
                "mimi_decoder.onnx"
                "mimi_encoder_int8.onnx"
                "text_conditioner.onnx"
            )
        elif [ "$MODEL_PRECISION" = "mixed" ]; then
            bundle_files=(
                "bundle.json"
                "tokenizer.model"
                "bos_before_voice.npy"
                "flow_lm_main_int8.onnx"
                "flow_lm_flow.onnx"
                "mimi_decoder.onnx"
                "mimi_encoder_int8.onnx"
                "text_conditioner.onnx"
            )
        else
            bundle_files=(
                "bundle.json"
                "tokenizer.model"
                "bos_before_voice.npy"
                "flow_lm_main_int8.onnx"
                "flow_lm_flow_int8.onnx"
                "mimi_decoder_int8.onnx"
                "mimi_encoder_int8.onnx"
                "text_conditioner_int8.onnx"
            )
        fi
        ;;
    english_2m_refl_2026-10)
        MODEL_BASE_URL="https://huggingface.co/btxev3/pocket-tts-onnx/resolve/main/$MODEL_BUNDLE"
        bundle_files=(
            "bundle.json"
            "tokenizer.model"
            "bos_before_voice.npy"
            "flow_lm_main.onnx"
            "flow_lm_flow.onnx"
            "mimi_decoder.onnx"
            "mimi_encoder_int8.onnx"
            "text_conditioner.onnx"
        )
        ;;
    english_2026-04)
        MODEL_BASE_URL="https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/$MODEL_BUNDLE"
        bundle_files=(
            "bundle.json"
            "tokenizer.model"
            "bos_before_voice.npy"
            "flow_lm_main_int8.onnx"
            "flow_lm_flow_int8.onnx"
            "mimi_decoder_int8.onnx"
            "mimi_encoder.onnx"
            "text_conditioner.onnx"
        )
        ;;
    *)
        echo "Unsupported model bundle '$MODEL_BUNDLE'." >&2
        echo "Supported bundles: english_2026-10_wer_rl, english_2026-10, english_18m_refl_2026-10, english_7m_refl_2026-10, english_2m_refl_2026-10, english_2026-04, dutch, french, french_24l, german, german_24l, italian, italian_24l, portuguese, portuguese_24l, spanish, spanish_24l" >&2
        exit 1
        ;;
esac

mkdir -p "$MODEL_DIR" "$MODEL_BUNDLE_DIR" "$VOICE_DIR" "$TMP_DIR"
rm -rf "$TMP_DIR"/*

echo "Downloading PocketTTS ONNX bundle '$MODEL_BUNDLE' ($MODEL_PRECISION)..."

rm -f \
    "$MODEL_DIR/lm_flow.int8.onnx" \
    "$MODEL_DIR/lm_main.int8.onnx" \
    "$MODEL_DIR/encoder.onnx" \
    "$MODEL_DIR/decoder.int8.onnx" \
    "$MODEL_DIR/text_conditioner.onnx" \
    "$MODEL_DIR/vocab.json" \
    "$MODEL_DIR/token_scores.json"
rm -rf "$MODEL_BUNDLE_DIR"
mkdir -p "$MODEL_BUNDLE_DIR"

for file_name in "${bundle_files[@]}"; do
    curl -L --fail --output "$MODEL_BUNDLE_DIR/$file_name" "$MODEL_BASE_URL/$file_name?download=true"
done

curl -L --fail --output "$VOICE_DIR/selfie.wav" "$DEFAULT_VOICE_URL"

echo "PocketTTS ONNX assets downloaded into $MODEL_BUNDLE_DIR and $VOICE_DIR"
