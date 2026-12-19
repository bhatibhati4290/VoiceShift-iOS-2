import SwiftUI
import AVFoundation
import UniformTypeIdentifiers
import UIKit

private struct ReferencePicker: UIViewControllerRepresentable {
    let finish: (URL?) -> Void
    final class Coordinator: NSObject, UIDocumentPickerDelegate {
        let finish: (URL?) -> Void
        init(_ finish: @escaping (URL?) -> Void) { self.finish = finish }
        func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
            finish(urls.first)
        }
        func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) { finish(nil) }
    }
    func makeCoordinator() -> Coordinator { Coordinator(finish) }
    func makeUIViewController(context: Context) -> UIDocumentPickerViewController {
        // Include generic data for WAVs misclassified by third-party providers.
        let picker = UIDocumentPickerViewController(forOpeningContentTypes: [.audio, .wav, .data], asCopy: true)
        picker.delegate = context.coordinator
        picker.allowsMultipleSelection = false
        return picker
    }
    func updateUIViewController(_ controller: UIDocumentPickerViewController, context: Context) {}
}

@main struct VoiceShiftApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

private final class Clip {
    let pcm: AVAudioPCMBuffer
    let complete = DispatchSemaphore(value: 0)
    let requested: Int
    init?(_ rate: Double, seconds: Int) {
        requested = seconds * 22050
        guard rate > 0, rate <= 384000,
              let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(rate * (Double(seconds) + 0.05)))
        else { return nil }
        pcm = buffer
    }

    private var expected: AVAudioFramePosition?
    private(set) var gaps = 0
    private(set) var timed = 0
    func tap() -> AVAudioNodeTapBlock { { [self] buffer, time in
        guard pcm.frameLength < pcm.frameCapacity else { return }
        if time.isSampleTimeValid {
            if let expected, time.sampleTime != expected { gaps += 1 }
            expected = time.sampleTime + Int64(buffer.frameLength)
            timed += 1
        }
        append(buffer)
    } }

    func append(_ source: AVAudioPCMBuffer) {
        let count = min(source.frameLength, pcm.frameCapacity - pcm.frameLength)
        guard count > 0, let src = source.floatChannelData?[0],
              let dst = pcm.floatChannelData?[0] else { return }
        dst.advanced(by: Int(pcm.frameLength)).update(from: src, count: Int(count))
        pcm.frameLength += count
        if pcm.frameLength == pcm.frameCapacity { complete.signal() }
    }

    func hasFinished() -> Bool { complete.wait(timeout: .now()) == .success }

    func window() throws -> [Float] {
        guard let format = AVAudioFormat(standardFormatWithSampleRate: 22050, channels: 1),
              let converter = AVAudioConverter(from: pcm.format, to: format),
              let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(requested + 4000))
        else { throw ProbeError.capture }
        var sent = false
        var error: NSError?
        let status = converter.convert(to: output, error: &error) { [self] _, flag in
            if sent { flag.pointee = .endOfStream; return nil }
            sent = true
            flag.pointee = .haveData
            return pcm
        }
        guard status != .error, output.frameLength >= UInt32(requested),
              let data = output.floatChannelData?[0] else { throw ProbeError.capture }
        return Array(UnsafeBufferPointer(start: data, count: requested))
    }
}

private enum ProbeError: Error { case capture, invalidAudio }


@MainActor private final class Lab: ObservableObject {
    @Published var busy = false
    @Published var status = "Choose a reference to begin"
    @Published var duration = 15
    @Published var fast = true
    @Published var steps = 3
    @Published var extended = false
    @Published var accelerated = false
    private var converter: SeedEngine?
    @Published var lift = false
    @Published var diagnostics = ""
    @Published var reference: [Float]?
    @Published var source: [Float]?
    @Published var audio: [Float]?
    @Published var result = ""
    @Published var route = ""
    @Published var refName = ""
    private var engine = AVAudioEngine()
    private let session = AVAudioSession.sharedInstance()
    private var task: Task<Void,Never>?
    private var worker: Task<[Float],Error>?
    private var tapped = false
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


    func clear() {
        generation = UUID()
        task?.cancel()
        worker?.cancel()
        worker = nil
        converter = nil
        closeAudio()
        source = nil
        reference = nil
        audio = nil
        busy = false
        result = ""
        refName = ""
        diagnostics = ""
        status = "Cleared"
    }
    func load(_ url: URL, phrase: Bool) {
        guard !busy else { return }
        let id = generation
        busy = true
        let length = duration
        status = phrase ? "Reading phrase…" : "Reading reference…"
        task = Task {
            defer { if id == generation { busy = false } }
            do {
                let values = try await Task.detached(priority: .userInitiated) {
                    defer {
                        let tmp = FileManager.default.temporaryDirectory.resolvingSymlinksInPath().path + "/"
                        if url.resolvingSymlinksInPath().path.hasPrefix(tmp) { try? FileManager.default.removeItem(at: url) }
                    }
                    return try VoiceProfile.fromFile(url, phrase: phrase, seconds: length)
                }.value
                guard generation == id else { return }
                if phrase {
                    source = values
                    diagnostics = "From Files · " + url.lastPathComponent
                } else {
                    converter = nil
                    reference = values
                    refName = url.lastPathComponent
                }
                audio = nil
                result = ""
                status = phrase ? "Phrase ready" : "Reference ready"
            } catch { if id == generation { status = error.localizedDescription } }
        }
    }
    func record(reference: Bool = false) {
        guard !busy else { return }
        generation = UUID()
        audio = nil
        result = ""
        let seconds = reference ? 15 : duration
        let ticks = (seconds + 3) * 20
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
                      let clip = Clip(format.sampleRate, seconds: seconds) else { throw ProbeError.capture }
                input.installTap(onBus: 0, bufferSize: 1024, format: format, block: clip.tap())
                tapped = true
                try engine.start()
                for tick in 0..<ticks {
                    if tick % 20 == 0 { status = tick < seconds * 20 ? "Speak now · \(seconds - tick / 20) s" : "Finishing capture…" }
                    try await Task.sleep(for: .milliseconds(50))
                    guard id == generation else { return }
                    if clip.hasFinished() { break }
                    if tick == ticks - 1 { throw ProbeError.capture }
                }
                closeAudio()
                let raw = try clip.window()

                let sample = try reference ? VoiceProfile.select(raw, paired: true) : VoiceProfile.phraseSamples(raw)
                if reference {
                    converter = nil
                    self.reference = sample
                    refName = "Recorded reference"
                } else {
                    source = sample
                    let peak = raw.reduce(Float.zero) { max($0,abs($1)) }
                    let timing = clip.timed < 2 ? "Timing unavailable" : "\(clip.gaps) timestamp breaks"
                    diagnostics = route + String(format: " · peak %.1f dBFS · ",20*log10(max(peak,0.00001))) + timing
                }
                status = reference ? "Reference ready" : "Recording ready"
            } catch { if id == generation { status = error.localizedDescription } }
        }
    }

    func convert() {
        guard !busy, let source, let reference, let dir = Bundle.main.resourceURL else { return }
        let id = generation, count = steps, boosted = lift
        let profile = Array(reference.prefix(extended ? 220500 : 110250))
        if converter == nil { converter = try? SeedEngine(dir) }
        guard let runner = converter else { status = "Unable to prepare model"; return }
        let useML = accelerated, quick = fast
        status = "Loading Seed Tiny"
        busy = true
        audio = nil
        result = ""
        let start = ProcessInfo.processInfo.systemUptime
        let job = Task.detached(priority: .userInitiated) {
            try runner.convert(source: boosted ? Levels.lift(source) : source, reference: profile, steps: count, accelerated: useML, fast: quick) { stage in
                Task { @MainActor [weak self] in
                    if let self, self.generation == id && self.busy { self.status = stage }
                }
            }
        }
        worker = job
        task = Task {
            defer { if generation == id { busy = false; worker = nil } }
            do {
                let output = try await job.value
                guard id == generation else { return }
                audio = output
                let elapsed = ProcessInfo.processInfo.systemUptime - start
                result = String(format: "%d steps · %.1f s processing · %.1f× clip length",count,elapsed,elapsed/(Double(source.count)/22050))
                result += boosted ? " · Lift on" : " · Lift off"
                result += "\n" + runner.report
                result += "\n" + Levels.check(source, output)
                status = "Conversion ready"
            } catch { if id == generation { status = error.localizedDescription + (useML ? " Try CPU." : "") } }
        }
    }
    func play() {
        guard !busy, let audio else { return }
        status = "Playing converted clip"
        startPlayback(audio)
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
                    self.status = "Ready"
                }
            }
            node.play()
        } catch { closeAudio(); busy = false; status = "Playback unavailable" }
    }
}


struct ContentView: View {
    @Environment(\.scenePhase) private var phase
    @StateObject private var lab = Lab()
    @State private var picking = false
    @State private var phrase = false
    var body: some View {
        NavigationStack {
            List {
                Section {
                    HStack {
                        if lab.busy { ProgressView() }
                        Text(lab.status).font(.headline)
                    }
                    if !lab.result.isEmpty { Text(lab.result).monospacedDigit() }
                    if lab.audio != nil {
                        Button("Play converted clip", systemImage: "play.fill") { lab.play() }.disabled(lab.busy)
                    }
                } header: { Text("Seed-VC Tiny · Test 4") }
                Section("1   Reference voice") {
                    if !lab.refName.isEmpty { Label(lab.refName, systemImage: "checkmark.circle.fill") }
                    Button("Import WAV or M4A", systemImage: "folder") { phrase = false; picking = true }
                    Button("Record 15 seconds", systemImage: "mic") { lab.record(reference: true) }
                    if let voice = lab.reference {
                        if voice.count == 220500 {
                            Toggle("Use 10 seconds of reference", isOn: $lab.extended)
                        } else { Text("One usable 5-second section").font(.footnote) }
                    }
                    Text("Use your voice or a speaker who gave permission. Import 15–30 seconds of clean speech. Switch off the longer reference for a 5-second comparison.").font(.footnote)
                }.disabled(lab.busy)
                Section("2   Your phrase") {
                    Picker("Next phrase", selection: $lab.duration) {
                        Text("5 seconds").tag(5)
                        Text("15 seconds").tag(15)
                    }.pickerStyle(.segmented)
                    Button("Record \(lab.duration) seconds", systemImage: "waveform") { lab.record() }
                    Button("Import phrase · up to \(lab.duration) seconds", systemImage: "folder") { phrase = true; picking = true }
                    if let take = lab.source { Text("\(take.count/22050) s · " + lab.diagnostics).font(.footnote) }
                    Toggle("Lift quiet syllables", isOn: $lab.lift)
                    Text("Convert again to apply changes. Lift raises softer sections by up to 6 dB before conversion.").font(.footnote)
                }.disabled(lab.busy)
                Section("3   Convert") {
                    Picker("Conversion", selection: $lab.fast) {
                        Text("Fast").tag(true)
                        Text("Guided").tag(false)
                    }.pickerStyle(.segmented)
                    Text("Fast uses one prediction per step. Guided adds a second prediction to strengthen conditioning. Convert again to apply changes.").font(.footnote)
                    Picker("Diffusion steps", selection: $lab.steps) {
                        ForEach([2,3,5,10], id: \.self) { n in Text("\(n) steps").tag(n) }
                    }.pickerStyle(.segmented)
                    Toggle("Try Core ML for steps", isOn: $lab.accelerated)
                    Text("Start on CPU. Convert twice to compare fresh and cached timing. Core ML may take longer to start or fall back to CPU. Turn it off if it fails.").font(.footnote)
                    Button("Convert on iPhone", systemImage: "wand.and.stars") { lab.convert() }
                        .disabled(lab.reference == nil || lab.source == nil)
                }.disabled(lab.busy)
                Section {
                    Button("Stop and clear all audio", role: .destructive) { lab.clear() }
                } footer: {
                    Text("Only converted speech plays. No uploads or saved profiles. Leaving the app clears both clips. An active model operation can take a moment to stop.")
                }
            }.navigationTitle("VoiceShift Tiny")
        }
        .fullScreenCover(isPresented: $picking) {
            ReferencePicker { url in
                picking = false
                if let url { lab.load(url, phrase: phrase) }
            }
        }
        .onChange(of: phase) { _, next in if next == .background { lab.clear() } }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in lab.clear() }
    }
}
