param(
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')]
    [string]$ModelBundle = "english_2026-10_wer_rl",
    [ValidateSet("mixed", "int8", "fp32")]
    [string]$ModelPrecision = "mixed"
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PluginDir = Split-Path -Parent $ScriptDir
$ModelDir = Join-Path $PluginDir "model"
$ModelBundleDir = Join-Path $ModelDir $ModelBundle
$VoiceDir = Join-Path $PluginDir "assets\voices"
$TmpDir = Join-Path $PluginDir ".tmp\pocket-tts"
$DefaultVoiceUrl = "https://huggingface.co/kyutai/tts-voices/resolve/main/voice-donations/Selfie.wav"

switch ($ModelBundle) {
    { $_ -in @("english_2026-10_wer_rl", "english_2026-10", "french", "french_24l", "german_24l", "italian_24l", "portuguese_24l", "spanish_24l") } {
        $ModelBaseUrl = "https://huggingface.co/stephvax/pocket-tts-onnx/resolve/main/onnx/$ModelBundle"
        if ($ModelPrecision -eq "int8") {
            $BundleFiles = @(
                "bundle.json",
                "tokenizer.model",
                "bos_before_voice.npy",
                "flow_lm_main_int8.onnx",
                "flow_lm_flow_int8.onnx",
                "mimi_decoder_int8.onnx",
                "mimi_encoder.onnx",
                "text_conditioner.onnx"
            )
        }
        else {
            $BundleFiles = @(
                "bundle.json",
                "tokenizer.model",
                "bos_before_voice.npy",
                "flow_lm_main_int8.onnx",
                "flow_lm_flow.onnx",
                "mimi_decoder.onnx",
                "mimi_encoder.onnx",
                "text_conditioner.onnx"
            )
        }
    }
    { $_ -in @("dutch", "german", "italian", "portuguese", "spanish") } {
        $ModelBaseUrl = "https://huggingface.co/btxev3/pocket-tts-onnx/resolve/main/$ModelBundle"
        $BundleFiles = @(
            "bundle.json",
            "tokenizer.model",
            "bos_before_voice.npy",
            "flow_lm_main_int8.onnx",
            "flow_lm_flow_int8.onnx",
            "mimi_decoder_int8.onnx",
            "mimi_encoder_int8.onnx",
            "text_conditioner_int8.onnx"
        )
    }
    { $_ -in @("english_18m_refl_2026-10", "english_7m_refl_2026-10") } {
        $ModelBaseUrl = "https://huggingface.co/btxev3/pocket-tts-onnx/resolve/main/$ModelBundle"
        if ($ModelPrecision -eq "fp32") {
            $BundleFiles = @(
                "bundle.json",
                "tokenizer.model",
                "bos_before_voice.npy",
                "flow_lm_main.onnx",
                "flow_lm_flow.onnx",
                "mimi_decoder.onnx",
                "mimi_encoder_int8.onnx",
                "text_conditioner.onnx"
            )
        }
        elseif ($ModelPrecision -eq "mixed") {
            $BundleFiles = @(
                "bundle.json",
                "tokenizer.model",
                "bos_before_voice.npy",
                "flow_lm_main_int8.onnx",
                "flow_lm_flow.onnx",
                "mimi_decoder.onnx",
                "mimi_encoder_int8.onnx",
                "text_conditioner.onnx"
            )
        }
        else {
            $BundleFiles = @(
                "bundle.json",
                "tokenizer.model",
                "bos_before_voice.npy",
                "flow_lm_main_int8.onnx",
                "flow_lm_flow_int8.onnx",
                "mimi_decoder_int8.onnx",
                "mimi_encoder_int8.onnx",
                "text_conditioner_int8.onnx"
            )
        }
    }
    "english_2m_refl_2026-10" {
        $ModelBaseUrl = "https://huggingface.co/btxev3/pocket-tts-onnx/resolve/main/$ModelBundle"
        $BundleFiles = @(
            "bundle.json",
            "tokenizer.model",
            "bos_before_voice.npy",
            "flow_lm_main.onnx",
            "flow_lm_flow.onnx",
            "mimi_decoder.onnx",
            "mimi_encoder_int8.onnx",
            "text_conditioner.onnx"
        )
    }
    "english_2026-04" {
        $ModelBaseUrl = "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/$ModelBundle"
        $BundleFiles = @(
            "bundle.json",
            "tokenizer.model",
            "bos_before_voice.npy",
            "flow_lm_main_int8.onnx",
            "flow_lm_flow_int8.onnx",
            "mimi_decoder_int8.onnx",
            "mimi_encoder.onnx",
            "text_conditioner.onnx"
        )
    }
    default {
        throw "Unsupported model bundle '$ModelBundle'. Supported bundles: english_2026-10_wer_rl, english_2026-10, english_18m_refl_2026-10, english_7m_refl_2026-10, english_2m_refl_2026-10, english_2026-04, dutch, french, french_24l, german, german_24l, italian, italian_24l, portuguese, portuguese_24l, spanish, spanish_24l"
    }
}

New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
New-Item -ItemType Directory -Force -Path $ModelBundleDir | Out-Null
New-Item -ItemType Directory -Force -Path $VoiceDir | Out-Null
if (Test-Path $TmpDir) {
    Remove-Item -Recurse -Force $TmpDir
}
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

Write-Host "Downloading PocketTTS ONNX bundle '$ModelBundle' ($ModelPrecision)..."

@(
    "lm_flow.int8.onnx",
    "lm_main.int8.onnx",
    "encoder.onnx",
    "decoder.int8.onnx",
    "text_conditioner.onnx",
    "vocab.json",
    "token_scores.json"
) | ForEach-Object {
    $LegacyFile = Join-Path $ModelDir $_
    if (Test-Path $LegacyFile) {
        Remove-Item -Force $LegacyFile
    }
}

if (Test-Path $ModelBundleDir) {
    Remove-Item -Recurse -Force $ModelBundleDir
}
New-Item -ItemType Directory -Force -Path $ModelBundleDir | Out-Null

$BundleFiles | ForEach-Object {
    $TargetPath = Join-Path $ModelBundleDir $_
    $ModelUrl = "{0}/{1}?download=true" -f $ModelBaseUrl, $_
    Invoke-WebRequest -Uri $ModelUrl -OutFile $TargetPath
}

Invoke-WebRequest -Uri $DefaultVoiceUrl -OutFile (Join-Path $VoiceDir "selfie.wav")

Write-Host "PocketTTS ONNX assets downloaded into $ModelBundleDir and $VoiceDir"
