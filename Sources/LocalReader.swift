import AVFoundation
import Speech
import SwiftUI

@MainActor final class LocalReader: ObservableObject {
    @Published var text = ""
    @Published var localeID = "en-IN"
    @Published var voiceID = ""
    @Published var speaking = false
    private let synth = AVSpeechSynthesizer()
    private var recognition: SFSpeechRecognitionTask?
    private var recognizer: SFSpeechRecognizer?
    private var timeout: Task<Void, Never>?
    private var token = UUID()
    private var monitor: Task<Void, Never>?
    var installed: [AVSpeechSynthesisVoice] { AVSpeechSynthesisVoice.speechVoices().filter {
        !$0.voiceTraits.contains(.isPersonalVoice) && !$0.voiceTraits.contains(.isNoveltyVoice)
    }
    }
    var choices: [AVSpeechSynthesisVoice] {
        let prefix = String(localeID.prefix(2)) + "-"
        return installed.filter { $0.language.hasPrefix(prefix) }.sorted {
            if $0.quality != $1.quality { return $0.quality.rawValue > $1.quality.rawValue }
            if ($0.language == localeID) != ($1.language == localeID) { return $0.language == localeID }
            return $0.name < $1.name
        }
    }
    var selected: AVSpeechSynthesisVoice? {
        choices.first(where: { $0.identifier == voiceID }) ?? choices.first
    }
    func clear() {
        token = UUID()
        timeout?.cancel()
        monitor?.cancel()
        recognition?.cancel()
        recognition = nil
        recognizer = nil
        synth.stopSpeaking(at: .immediate)
        speaking = false
        text = ""
    }
    func authorize() async -> Bool {
        let permission: SFSpeechRecognizerAuthorizationStatus = await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0) }
        }
        return permission == .authorized
    }
    func available() -> Bool {
        guard let engine = SFSpeechRecognizer(locale: Locale(identifier: localeID)) else { return false }
        return engine.supportsOnDeviceRecognition && engine.isAvailable
    }
    func recognize(_ audio: [Float], completion: @escaping @MainActor (String) -> Void) {
        guard let engine = SFSpeechRecognizer(locale: Locale(identifier: localeID)),
              engine.supportsOnDeviceRecognition, engine.isAvailable,
              let format = AVAudioFormat(standardFormatWithSampleRate: 22050, channels: 1),
              let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.count)),
              let data = pcm.floatChannelData?[0], !audio.isEmpty else {
            completion("Offline recognition unavailable. Try another language.")
            return
        }
        pcm.frameLength = pcm.frameCapacity
        audio.withUnsafeBufferPointer { data.update(from: $0.baseAddress!, count: audio.count) }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = false
        request.taskHint = .dictation
        recognizer = engine
        let id = token
        recognition = engine.recognitionTask(with: request) { [weak self] result, error in
            guard error != nil || result?.isFinal == true else { return }
            let words = result?.bestTranscription.formattedString ?? ""
            Task { @MainActor in
                guard let self, self.token == id else { return }
                self.token = UUID()
                self.timeout?.cancel()
                self.recognition = nil
                self.recognizer = nil
                self.text = words
                completion(words.isEmpty ? "No words recognized offline. Try a clearer phrase." : "Check the words, then play the new voice.")
            }
        }
        request.append(pcm)
        request.endAudio()
        timeout = Task { [weak self] in
            try? await Task.sleep(for: .seconds(15))
            guard !Task.isCancelled, let self, self.token == id else { return }
            self.clear()
            completion("Recognition timed out. Try another offline language.")
        }
    }
    func speak(_ words: String) {
        guard !speaking, let voice = selected, !words.isEmpty else { return }
        let utterance = AVSpeechUtterance(string: words)
        utterance.voice = voice
        speaking = true
        synth.usesApplicationAudioSession = false
        synth.speak(utterance)
        monitor = Task { [weak self] in
            repeat {
                try? await Task.sleep(for: .milliseconds(250))
                if Task.isCancelled { return }
            } while self?.synth.isSpeaking == true
            self?.speaking = false
        }
    }
}

struct ReaderSettings: View {
    @ObservedObject var reader: LocalReader
    var busy: Bool
    var body: some View {
        Section("Offline Revoice") {
            Picker("Spoken language", selection: $reader.localeID) {
                Text("English (India)").tag("en-IN")
                Text("English (US)").tag("en-US")
                Text("English (UK)").tag("en-GB")
                Text("Hindi").tag("hi-IN")
            }.onChange(of: reader.localeID) { _, _ in
                reader.clear()
                reader.voiceID = ""
            }
            if !reader.available() {
                Text("Offline dictation is unavailable for this language. Use Direct to convert speech, or enter words below.").font(.footnote)
            }
            if let selected = reader.selected {
                Picker("Playback voice", selection: Binding(get: { reader.selected?.identifier ?? "" }, set: { reader.voiceID = $0 })) {
                    ForEach(reader.choices, id: \.identifier) { voice in
                        Text(voice.name + " · " + voice.language + (voice.quality == .premium ? " · Premium" : voice.quality == .enhanced ? " · Enhanced" : "")).tag(voice.identifier)
                    }
                }
                Button("Listen to " + selected.name) {
                    reader.speak(reader.localeID == "hi-IN" ? "नमस्ते, आज आपका दिन कैसा रहा?" : "Hey, how was your day? I just got home.")
                }
                TextField(reader.localeID == "hi-IN" ? "हिंदी में लिखें" : "Enter or correct words", text: $reader.text, axis: .vertical)
                    .autocorrectionDisabled()
                if !reader.text.isEmpty {
                    Button("Play revoiced words") { reader.speak(reader.text) }
                }
            } else {
                Text("No matching iPhone voice is installed. Direct can still convert your recording without a system voice.")
            }
            Text("Speech is recognized on this device and read aloud. Words and timing may change. Try an Enhanced or Premium voice if available.").font(.footnote)
        }.disabled(busy || reader.speaking)
    }
}
