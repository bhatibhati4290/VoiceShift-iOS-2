import SwiftUI
import AVFoundation

@main struct VoiceShiftApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

private let frames = 16640

// The tap only copies channel zero. Resampling and inference happen after capture.
private final class Clip {
    let pcm: AVAudioPCMBuffer
    init?(_ rate: Double) {
        guard rate > 0, rate <= 384000,
              let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(rate * 2))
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
    }

    func window() throws -> [Float] {
        guard let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
              let converter = AVAudioConverter(from: pcm.format, to: format),
              let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 33000)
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
        let offset = (Int(output.frameLength) - frames) / 2
        return Array(UnsafeBufferPointer(start: data.advanced(by: offset), count: frames))
    }
}

private enum ProbeError: Error { case capture, invalidAudio }

@MainActor private final class Probe: ObservableObject {
    @Published var status = "Ready"
    @Published var busy = false
    @Published var level: Float = 0
    @Published var preview: [Float]?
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
        generation = UUID()
        task?.cancel()
        closeAudio()
        busy = false
        level = 0
        preview = nil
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
                try session.setCategory(.record, mode: .measurement)
                try session.setActive(true)
                let input = engine.inputNode
                let format = input.outputFormat(forBus: 0)
                guard format.channelCount > 0, !format.isInterleaved,
                      let clip = Clip(format.sampleRate) else { throw ProbeError.capture }
                input.installTap(onBus: 0, bufferSize: 1024, format: format, block: clip.tap())
                tapped = true
                try engine.start()
                status = "Speak now for two seconds"
                try await Task.sleep(for: .seconds(2))
                guard id == generation else { return }
                closeAudio()
                let samples = try clip.window()
                level = samples.map { abs($0) }.max() ?? 0
                guard level.isFinite, level > 0.001 else {
                    status = "Signal too quiet. Try speaking closer."
                    return
                }
                status = "Converting locally…"
                let result = try await Task.detached(priority: .userInitiated) {
                    try NeuralVoiceEngine(sampleCount: frames).convert(samples)
                }.value
                guard id == generation else { return }
                guard result != samples, result.contains(where: { abs($0) > 0.0001 })
                else { throw ProbeError.invalidAudio }
                preview = result.map { min(1, max(-1, $0)) }
                status = "Converted preview ready"
            } catch NeuralVoiceEngine.EngineError.missingModel {
                if id == generation { status = "Microphone works. No model installed." }
            } catch {
                if id == generation { status = "Test stopped. No audio available. \(error)" }
            }
        }
    }

    func play() {
        guard let preview, !busy,
              let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(frames))
        else { return }
        busy = true
        let id = generation
        do {
            try session.setCategory(.playback)
            try session.setActive(true)
            buffer.frameLength = UInt32(frames)
            preview.withUnsafeBufferPointer {
                buffer.floatChannelData![0].update(from: $0.baseAddress!, count: frames)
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
                Section("Microphone test") {
                    Text(probe.status)
                    ProgressView(value: min(probe.level, 1)) { Text("Peak input") }
                    Button("Record 2 seconds") { probe.record() }.disabled(probe.busy)
                    if probe.preview != nil {
                        Button("Play converted clip") { probe.play() }.disabled(probe.busy)
                    }
                    Button("Stop and clear", role: .destructive) { probe.reset() }
                }
                Section("Local preview") {
                    Text("Only the middle 1.04 seconds are tested. Audio stays in memory and clears when you leave the app. No call audio is routed.")
                }
            }.navigationTitle("VoiceShift")
        }
        .onChange(of: phase) { _, next in if next == .background { probe.reset() } }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in probe.reset() }
    }
}
