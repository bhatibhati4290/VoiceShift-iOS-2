#!/usr/bin/env bash
set -euo pipefail
mkdir -p Native SpeechAssets/{hi,en} downloads
fetch_archive() {
  local remote="$1" digest="$2" archive="downloads/${1##*/}.tar.bz2"
  curl --retry 3 -fsSL "https://github.com/k2-fsa/sherpa-onnx/releases/download/$remote.tar.bz2" -o "$archive"
  echo "$digest  $archive" | shasum -a 256 -c -
  tar xjf "$archive" -C downloads
}
fetch_archive v1.12.29/sherpa-onnx-v1.12.29-ios 02b70d5fdd8fddc2ddb5c6bdddbc7f60ac871063857fe528588e336f4a05de66
fetch_archive asr-models/sherpa-onnx-whisper-small 486a46afbb7ba798507190ffe02fea2dd726049af212e774537efac6afb210a6
fetch_archive tts-models/vits-piper-hi_IN-rohan-medium f0bb7781724951e9c90c49f68abfe821cffcbc198a9ae0031366d045a6ad5488
fetch_archive tts-models/vits-piper-en_US-lessac-medium 9e3febfacf0abf4270172d2958bcec246032b7e88efc2720840cc80c93de334e
cp "$(find downloads -path '*/ios-arm64/libsherpa-onnx.a' -print -quit)" Native/
cp "$(find downloads -path '*/ios-arm64/onnxruntime.a' -print -quit)" Native/
cp "$(find downloads -path '*/ios-arm64/Headers/sherpa-onnx/c-api/c-api.h' -print -quit)" Native/
cp downloads/sherpa-onnx-whisper-small/small-{encoder.int8.onnx,decoder.int8.onnx,tokens.txt} SpeechAssets/
for lang in hi en; do
  dir=(downloads/vits-piper-${lang}_*-medium)
  cp "$dir/"*.onnx "SpeechAssets/$lang/model.onnx"
  cp "$dir/tokens.txt" "$dir/MODEL_CARD" "SpeechAssets/$lang/"
done
cp -R downloads/vits-piper-hi_IN-rohan-medium/espeak-ng-data SpeechAssets/
curl -fsSL --retry 2 https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v1.12.29/LICENSE -o SpeechAssets/Sherpa-LICENSE.txt
curl -fsSL --retry 2 https://raw.githubusercontent.com/openai/whisper/main/LICENSE -o SpeechAssets/Whisper-LICENSE.txt
curl -fsSL --retry 2 https://raw.githubusercontent.com/microsoft/onnxruntime/v1.17.1/LICENSE -o SpeechAssets/ORT-LICENSE.txt
curl -fsSL --retry 2 https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/COPYING -o SpeechAssets/eSpeak-COPYING.txt
du -sh SpeechAssets Native
python tools/encode_tokens.py SpeechAssets/small-tokens.txt
