import SwiftUI
import AVFoundation

@main struct VoiceShiftApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

private let frames = 110250
private let modelFrames = 431 * 256

// One gain per take avoids pumping in pauses. Preserve headroom for plosives.
private struct SpeechLevel {
    let peak: Float
    let active: Float
    var db: Int { Int((20 * log10(max(peak, 0.00001))).rounded()) }

    init(_ samples: [Float]) throws {
        guard samples.count == frames, samples.allSatisfy({ $0.isFinite }) else {
            throw ProbeError.invalidAudio
        }
        peak = samples.reduce(Float.zero) { max($0, abs($1)) }
        var energies = [Float]()
        for start in stride(from: 0, to: frames, by: 441) {
            let sum = samples[start..<(start+441)].reduce(Float.zero) { $0 + $1 * $1 }
            energies.append(sqrt(sum / 441))
        }
        energies.sort()
        active = energies[energies.count * 9 / 10]
        guard active.isFinite else { throw ProbeError.invalidAudio }
    }

    func gain(target: Float, limit: Float) -> Float {
        min(limit, target / max(active, 0.00001), 0.89 / max(peak, 0.00001))
    }
}

private enum Voice: String, CaseIterable {
    case india = "India"
    case usa = "US"
    var title: String { self == .india ? "India" : "US" }
}

private struct Take {
    let audio: [Float]
    let modelDB: Int
    let playDB: Int

    init(_ result: [Float]) throws {
        let output = try SpeechLevel(result)
        guard output.active > 0.0001 else { throw ProbeError.invalidAudio }
        let boost = output.gain(target: 0.105, limit: 8)
        let playback = result.map { $0 * boost }
        audio = playback
        modelDB = output.db
        playDB = try SpeechLevel(playback).db
    }

    static func example(_ voice: Voice, softer: Bool) throws -> Take {
        guard let url = Bundle.main.url(forResource: voice.rawValue + (softer ? "Soft" : ""), withExtension: "f32") else {
            throw ProbeError.invalidAudio
        }
        let bytes = try Data(contentsOf: url)
        guard bytes.count == frames * MemoryLayout<Float>.size else { throw ProbeError.invalidAudio }
        var result = [Float](repeating: 0, count: frames)
        _ = result.withUnsafeMutableBytes { bytes.copyBytes(to: $0) }
        return try Take(result)
    }
}

// 75 Hz high pass for handling noise. Keep the original peak for overload warnings.
private func prepareSpeech(_ samples: [Float]) -> [Float] {
    let a = Float(exp(-2.0 * Double.pi * 75.0 / 22050.0))
    var previous: Float = 0
    var filtered: Float = 0
    return samples.map { sample in
        filtered = a * (filtered + sample - previous)
        previous = sample
        return filtered
    }
}

private func render(_ samples: [Float], input: SpeechLevel, voice: Voice, softer: Bool) throws -> Take {
    let gain = input.gain(target: 0.055, limit: 5)
    let scaled = samples.map { $0 * gain }
    let padded = scaled + [Float](repeating: 0, count: modelFrames - frames)
    let converted = try NeuralVoiceEngine(sampleCount: modelFrames).convert(padded, alternate: voice == .usa, softer: softer)
    let result = Array(converted.prefix(frames))
    guard result != scaled, result != samples else { throw ProbeError.invalidAudio }
    return try Take(result)
}

// The tap only copies channel zero. Resampling and inference happen after capture.
private final class Clip {
    let pcm: AVAudioPCMBuffer
    let complete = DispatchSemaphore(value: 0)
    init?(_ rate: Double) {
        guard rate > 0, rate <= 384000,
              let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(rate * 5.05))
        else { return nil }
        pcm = buffer
    }

    func tap() -> AVAudioNodeTapBlock { { [self] buffer, _ in append(buffer) } }

    func append(_ source: AVAudioPCMBuffer) {
        let count = min(source.frameLength, pcm.frameCapacity - pcm.frameLength)
        guard count > 0, let src = source.floatChannelData?[0],
              let dst = pcm.floatChannelData?[0] else { return }
        dst.advanced(by: Int(pcm.frameLength)).update(from: src, count: Int(count))
        pcm.frameLength += count
        if pcm.frameLength == pcm.frameCapacity { complete.signal() }
    }

    func window() throws -> [Float] {
        guard let format = AVAudioFormat(standardFormatWithSampleRate: 22050, channels: 1),
              let converter = AVAudioConverter(from: pcm.format, to: format),
              let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 114000)
        else { throw ProbeError.capture }
        var sent = false
        var error: NSError?
        let status = converter.convert(to: output, error: &error) { [self] _, flag in
            if sent { flag.pointee = .endOfStream; return nil }
            sent = true
            flag.pointee = .haveData
            return pcm
        }
        guard status != .error, output.frameLength >= UInt32(frames),
              let data = output.floatChannelData?[0] else { throw ProbeError.capture }
        return Array(UnsafeBufferPointer(start: data, count: frames))
    }
}

private enum ProbeError: Error { case capture, invalidAudio }

@MainActor private final class Probe: ObservableObject {
    let reader = LocalReader()
    @Published var softer = true
    @Published var reading = false
    @Published var status = "Ready"
    @Published var busy = false
    @Published var micDB: Int?
    @Published var voice: Voice = .india
    @Published private var takes = [Voice: Take]()
    var preview: Take? { takes[voice] }
    @Published var route = ""
    private let session = AVAudioSession.sharedInstance()
    private var engine = AVAudioEngine()
    private var tapped = false
    private var task: Task<Void, Never>?
    private var player: AVAudioPlayerNode?
    private var generation = UUID()

    private func closeAudio() {
        player?.stop()
        player = nil
        if tapped { engine.inputNode.removeTap(onBus: 0); tapped = false }
        engine.stop()
        engine = AVAudioEngine()
        try? session.setActive(false, options: .notifyOthersOnDeactivation)
    }

    func reset() {
        reader.clear()
        generation = UUID()
        task?.cancel()
        closeAudio()
        busy = false
        micDB = nil
        takes.removeAll()
        route = ""
        status = "Ready"
    }

    func record() {
        reset()
        busy = true
        status = "Checking microphone access…"
        let id = generation
        task = Task {
            let allowed = await AVAudioApplication.requestRecordPermission()
            guard id == generation else { return }
            defer { if id == generation { closeAudio(); busy = false } }
            guard allowed else { status = "Allow microphone access in Settings."; return }
            do {
                try session.setCategory(.record, mode: .default)
                try session.setActive(true)
                route = session.currentRoute.inputs.first?.portName ?? "Microphone"
                let input = engine.inputNode
                let format = input.outputFormat(forBus: 0)
                guard format.channelCount > 0, !format.isInterleaved,
                      let clip = Clip(format.sampleRate) else { throw ProbeError.capture }
                input.installTap(onBus: 0, bufferSize: 1024, format: format, block: clip.tap())
                tapped = true
                try engine.start()
                for tick in 0..<140 {
                    if tick % 20 == 0 { status = tick < 100 ? "Speak now · \(5 - tick / 20) s" : "Finishing capture…" }
                    try await Task.sleep(for: .milliseconds(50))
                    guard id == generation else { return }
                    if clip.complete.wait(timeout: .now()) == .success { break }
                    if tick == 139 { throw ProbeError.capture }
                }
                closeAudio()
                let raw = try clip.window()
                let rawLevel = try SpeechLevel(raw)
                micDB = rawLevel.db
                if raw.lazy.filter({ abs($0) >= 0.995 }).prefix(40).count == 40 {
                    status = "Input overloaded. Move the phone farther away and record again."
                    return
                }
                let samples = prepareSpeech(raw)
                let inputLevel = try SpeechLevel(samples)
                guard inputLevel.active > 0.0005 else {
                    status = "Very little sound detected. Check the selected microphone."
                    return
                }
                if reading {
                    status = "Recognizing on this iPhone…"
                    let gain = inputLevel.gain(target: 0.065, limit: 5)
                    let words = await reader.recognize(samples.map { $0 * gain })
                    guard id == generation else { return }
                    reader.text = words
                    status = words.isEmpty ? "No words recognized. You can type a correction." : "Review the words, then play."
                    return
                }
                let soft = softer
                var rendered = [Voice: Take]()
                for option in Voice.allCases {
                    status = "Converting locally · " + option.title
                    let take = try await Task.detached(priority: .userInitiated) {
                        try autoreleasepool { try render(samples, input: inputLevel, voice: option, softer: soft) }
                    }.value
                    guard id == generation else { return }
                    rendered[option] = take
                }
                takes = rendered
                status = rawLevel.peak >= 0.99 ? "Ready · Input may be clipped. Speak more softly." : "Both versions ready"
            } catch NeuralVoiceEngine.EngineError.missingModel {
                if id == generation { status = "Microphone works. No model installed." }
            } catch {
                if id == generation { status = "Test stopped. No audio available. \(error)" }
            }
        }
    }

    func play(example: Bool = false) {
        guard !busy else { return }
        let take = example ? (try? Take.example(voice, softer: softer)) : preview
        guard let preview = take?.audio else { status = "Clip unavailable"; return }
        startPlayback(preview)
    }

    func revoice(_ words: String) {
        guard !busy else { return }
        guard words.utf16.count <= 600 else { status = "Please use a shorter sentence."; return }
        busy = true
        status = "Generating speech locally…"
        let id = generation
        task = Task {
            let samples = await reader.synthesize(words)
            guard generation == id else { return }
            guard let samples else { status = "Speech generation failed. Check the text."; busy = false; return }
            status = "Playing revoiced speech"
            startPlayback(samples)
        }
    }

    private func startPlayback(_ preview: [Float]) {
        guard !preview.isEmpty,
              let format = AVAudioFormat(standardFormatWithSampleRate: 22050, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(preview.count))
        else { busy = false; status = "Playback unavailable"; return }
        busy = true
        let id = generation
        do {
            try session.setCategory(.playback, mode: .default)
            try session.setActive(true)
            buffer.frameLength = UInt32(preview.count)
            preview.withUnsafeBufferPointer {
                buffer.floatChannelData![0].update(from: $0.baseAddress!, count: preview.count)
            }
            let node = AVAudioPlayerNode()
            player = node
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: format)
            try engine.start()
            node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
                Task { @MainActor in
                    guard let self, self.generation == id else { return }
                    self.closeAudio()
                    self.busy = false
                    if self.reading { self.status = "Ready" }
                }
            }
            node.play()
        } catch { closeAudio(); busy = false; status = "Playback unavailable" }
    }
}

struct ContentView: View {
    @StateObject private var probe = Probe()
    @Environment(\.scenePhase) private var phase
    var body: some View {
        NavigationStack {
            List {
                Section("VoiceShift · V6") {
                    Picker("Method", selection: $probe.reading) {
                        Text("Direct").tag(false)
                        Text("Revoice").tag(true)
                    }.pickerStyle(.segmented).disabled(probe.busy)
                    .onChange(of: probe.reading) { _, _ in probe.reset() }
                }
                if probe.reading {
                    ReaderSettings(reader: probe.reader, busy: probe.busy, play: probe.revoice)
                } else {
                Section("OpenVoice V2 · Stock voices") {
                    Picker("Voice", selection: $probe.voice) {
                        ForEach(Voice.allCases, id: \.self) { option in
                            Text(option.title).tag(option)
                        }
                    }.pickerStyle(.segmented).disabled(probe.busy)
                    Picker("Conversion", selection: $probe.softer) {
                        Text("Softer · 80%").tag(true)
                        Text("Original · 100%").tag(false)
                    }.pickerStyle(.segmented).disabled(probe.busy)
                    .onChange(of: probe.softer) { _, _ in probe.reset() }
                    Text("Softer keeps more of your vocal tone. Changing strength clears the take.").font(.footnote)
                    Button("Play " + probe.voice.title + " example") { probe.play(example: true) }.disabled(probe.busy)
                    Text("Speak Hindi or English directly. India and US are voice presets. The examples use prerecorded speech.").font(.footnote)
                }
                }
                Section("Microphone test") {
                    Text(probe.status)
                    Button("Record 5 seconds") { probe.record() }.disabled(probe.busy)
                    if probe.preview != nil {
                        Button("Play my clip · " + probe.voice.title) { probe.play() }.disabled(probe.busy)
                    }
                    Button("Stop and clear", role: .destructive) { probe.reset() }
                }
                if !probe.route.isEmpty {
                    Section("Peak levels") {
                        LabeledContent("Input", value: probe.route)
                        if let mic = probe.micDB { LabeledContent("Microphone", value: "\(mic) dBFS") }
                        if let model = probe.preview?.modelDB { LabeledContent("Model output", value: "\(model) dBFS") }
                        if let play = probe.preview?.playDB { LabeledContent("Playback", value: "\(play) dBFS") }
                        Text("Closer to 0 dBFS is louder. Use your normal speaking voice.").font(.footnote)
                    }
                }
                if !probe.reading {
                Section("Local preview") {
                    Text("Speak Hindi, English or a mix. No transcription is needed. The presets change vocal tone, not the language. Only converted audio plays. Audio stays in memory and clears when you leave the app. No call audio is routed.")
                }
                }
            }.navigationTitle("VoiceShift")
        }
        .onChange(of: phase) { _, next in if next == .background { probe.reset() } }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in probe.reset() }
    }
}
