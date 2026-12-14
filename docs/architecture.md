# VoiceShift iOS

Target: iPhone 16 Pro, certificate sideloading, Windows development via macOS CI.

## Requirements
- Offline neural speech-to-speech voice identity conversion, not pitch shifting.
- Evaluate LLVC with licensed weights; verify model export, stateful streaming equivalence and device latency before shipping.
- Target added latency below 100 ms; measure rather than assume.
- No voice uploads or persistent recordings by default. Use synthetic or consented target voices.
- Keep inference independent of audio routing. Test in an owned application first. WhatsApp integration is unverified and requires a supported or authorized audio interface; stock iOS does not provide a general virtual microphone.
- Fail closed (silence rather than raw microphone) in transformed-only mode.

## Milestones
1. Unsigned device IPA CI and local audio capture test.
2. Model licensing, export and numerical parity tests.
3. Streaming inference and latency/thermal benchmarks on device.
4. Authorized call integration feasibility test.

No neural model or WhatsApp integration is implemented yet.
