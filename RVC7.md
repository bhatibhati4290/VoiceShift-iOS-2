# VoiceShift 7 trained voices

This preview runs one-second model windows on recorded clips. It supports 5 and 15 second takes. It has no live call routing.

## Try a public example

Download one of the VCTK ONNX files from the RVC 7 release to Files. Select Import trained model, then record and convert a phrase. For an initial comparison use 125 Hz for Mp311 or 205 Hz for Fp280. Automatic pitch can be disabled. The app forgets the imported model when cleared or backgrounded. Your original file remains in Files.

## Preparing a private speaker

Use a single consenting speaker. Aim for 10–20 minutes of varied clear speech in a quiet room, including questions and different speaking styles. Keep separate untrained test sentences. A few 20-second clips are a starting point. Duplicating them does not create more speech variation. Keep recordings, checkpoints and exported voices outside public repositories.

## Convert an existing trained voice on Windows

This tool packages an existing RVC v2 40 kHz pitch-conditioned inference checkpoint and its matching 768-dimensional added IVF index. It does not train a new speaker or accept raw audio. Only use models and indexes you created or trust. The setup downloads software and model code, and conversion runs locally. Start with Python 3.11 x64 and Git installed. From the extracted source folder in PowerShell run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4 scipy transformers==4.46.3 huggingface-hub==0.30.2 onnx==1.17.0 onnxruntime==1.22.0 faiss-cpu==1.9.0 requests
.\.venv\Scripts\python.exe tools\pack_voice.py
```

Choose the two files from the same training run. Move the resulting ONNX file beside the checkpoint to iPhone Files. This is a VoiceShift-specific input layout. Generic ONNX exports do not work. On low-memory PCs close other apps before packaging.
