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
    @Published var status = "Record or import a short phrase"
    static let voices: [String] = {
        guard let url = Bundle.main.url(forResource: "Voices",withExtension: "txt"),
              let text = try? String(contentsOf:url,encoding:.utf8) else { return [] }
        return text.components(separatedBy:.newlines).filter { !$0.isEmpty }
    }()
    @Published var duration = 15
    @Published var trainedName = ""
    @Published var targetHz = 155.0
    @Published var voice = Lab.voices.first ?? ""
    @Published var pitch = 0.0
    @Published var expressive = true
    @Published var automatic = true
    @Published var strength = 45.0
    private var model: RVCEngine?
    @Published var lift = false
    @Published var diagnostics = ""
    @Published var source: [Float]?
    @Published var detector = "RMVPE"
    @Published var rendered = ""
    @Published var alternate: [Float]?
    @Published var audio: [Float]?
    @Published var result = ""
    @Published var route = ""
    private var engine = AVAudioEngine()
    private let session = AVAudioSession.sharedInstance()
    private var task: Task<Void,Never>?
    private var worker: Task<([Float], [Float]?, String),Error>?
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
        closeAudio()
        trainedName = ""; voice = Lab.voices.first ?? ""
        source = nil
        model = nil
        audio = nil; alternate = nil
        busy = false
        result = ""
        diagnostics = ""
        status = "Cleared"
    }
    func load(_ url: URL, target: Bool) {
        guard !busy else { return }
        let id = generation
        busy = true
        let length = duration
        status = target ? "Checking trained voice…" : "Reading phrase…"
        task = Task {
            defer { if id == generation { busy = false } }
            do {
                if target {
                    guard let dir = Bundle.main.resourceURL else { throw ProfileFailure.invalid }
                    let runner = try RVCEngine(dir)
                    try await Task.detached(priority:.userInitiated) {
                        let access = url.startAccessingSecurityScopedResource()
                        defer {
                            if access { url.stopAccessingSecurityScopedResource() }
                            let tmp = FileManager.default.temporaryDirectory.resolvingSymlinksInPath().path + "/"
                            if url.resolvingSymlinksInPath().path.hasPrefix(tmp) { try? FileManager.default.removeItem(at:url) }
                        }
                        try runner.install(url)
                    }.value
                    guard generation == id else { return }
                    model = runner
                    trainedName = url.deletingPathExtension().lastPathComponent
                    voice = "Trained"
                    audio = nil; alternate = nil; result = ""
                    status = "Trained voice ready"
                    return
                }
                let values = try await Task.detached(priority: .userInitiated) {
                    defer {
                        let tmp = FileManager.default.temporaryDirectory.resolvingSymlinksInPath().path + "/"
                        if url.resolvingSymlinksInPath().path.hasPrefix(tmp) { try? FileManager.default.removeItem(at: url) }
                    }
                    return try VoiceProfile.fromFile(url, phrase: !target, seconds: length)
                }.value
                guard generation == id else { return }
                source = values
                diagnostics = "From Files · " + url.lastPathComponent
                audio = nil; alternate = nil
                result = ""
                status = "Phrase ready"
            } catch { if id == generation { status = error.localizedDescription } }
        }
    }
    func record() {
        guard !busy else { return }
        generation = UUID()
        audio = nil; alternate = nil
        result = ""
        let seconds = duration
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

                let sample = try VoiceProfile.phraseSamples(raw)
                do {
                    source = sample
                    let peak = raw.reduce(Float.zero) { max($0,abs($1)) }
                    let timing = clip.timed < 2 ? "Timing unavailable" : "\(clip.gaps) timestamp breaks"
                    diagnostics = route + String(format: " · peak %.1f dBFS · ",20*log10(max(peak,0.00001))) + timing
                }
                status = "Recording ready"
            } catch { if id == generation { status = error.localizedDescription } }
        }
    }

    func convert() {
        guard !busy, let source, !voice.isEmpty, let dir = Bundle.main.resourceURL else { return }
        let id = generation, boosted = lift, name = voice, mix = Float(strength/100), tune = Float(pitch), auto = automatic, expression = expressive, mode = detector
        let targetPitch = Float(targetHz)
        if model == nil { model = try? RVCEngine(dir) }
        guard let runner = model else { status = "Cannot load model"; return }
        status = mode == "Both" ? "Converting RMVPE and YIN…" : "Converting with " + mode
        busy = true
        audio = nil; alternate = nil
        result = ""
        let start = ProcessInfo.processInfo.systemUptime
        let job = Task.detached(priority: .userInitiated) {
            let input = boosted ? Levels.lift(source) : source
            func render(_ neural: Bool) throws -> [Float] {
                try Task.checkCancellation()
                return try runner.convert(source: input, voice: name, strength: mix, semitones: tune, automatic: auto, expressive: expression, neural: neural, targetHz: targetPitch) { _ in }
            }
            let first = try render(mode != "YIN")
            let info = runner.report
            let second: [Float]? = mode == "Both" ? try render(false) : nil
            return (first, second, info + (second == nil ? "" : "\n" + runner.report))
        }
        worker = job
        task = Task {
            defer { if generation == id { busy = false; worker = nil } }
            do {
                let (output, other, timing) = try await job.value
                guard id == generation else { return }
                audio = output
                alternate = other
                rendered = mode == "YIN" ? "YIN" : "RMVPE"
                let elapsed = ProcessInfo.processInfo.systemUptime - start
                result = String(format: "%@ · %.0f%% · %.2f s · %.2f× clip length",name,mix*100,elapsed,elapsed/(Double(source.count)/22050))
                if name == "Trained" { result += " · " + trainedName }
                result += expression ? " · Expressive" : " · Expression off"
                result += boosted ? " · Lift on" : " · Lift off"
                result += "\n" + timing + "\n" + Levels.check(source, output)
                status = "Conversion ready"
            } catch { if id == generation { status = error.localizedDescription } }
        }
    }
    func play(other: Bool = false) {
        guard !busy, let audio = (other ? alternate : self.audio) else { return }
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
    @State private var target = false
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
                        Button("Play " + lab.rendered, systemImage: "play.fill") { lab.play() }.disabled(lab.busy)
                    }
                    if lab.alternate != nil {
                        Button("Play YIN", systemImage: "play.fill") { lab.play(other: true) }.disabled(lab.busy)
                    }
                } header: { Text("RVC 7 · Trained voice test") }
                Section("1   Target voice") {
                    Picker("Voice", selection: $lab.voice) {
                        if !lab.trainedName.isEmpty { Text(lab.trainedName).tag("Trained") }
                        ForEach(Lab.voices,id: \.self) { id in
                            Text(id.hasPrefix("M") ? "Male · 226" : "Female · 231").tag(id)
                        }
                    }.pickerStyle(.navigationLink)
                    if lab.voice == "Trained" && lab.automatic {
                        Text("Target pitch · \(Int(lab.targetHz)) Hz")
                        Slider(value:$lab.targetHz,in:80...300,step:5)
                    }
                    Picker("Pitch detector", selection: $lab.detector) {
                        ForEach(["RMVPE","YIN","Both"], id: \.self) { Text($0) }
                    }.pickerStyle(.segmented)
                    Text("Both converts twice with the same settings. Speech analysis is shared. First use includes model loading.").font(.footnote)
                    Toggle("Preserve expression", isOn: $lab.expressive)
                    Text("Turn off to disable accent and loudness adjustments.").font(.footnote)
                    Toggle("Match pitch automatically", isOn: $lab.automatic)
                    Stepper("Pitch trim · \(Int(lab.pitch)) semitones", value: $lab.pitch, in: -12...12)
                    Text("Retrieval strength · \(Int(lab.strength))%")
                    Slider(value: $lab.strength,in: 0...100,step: 5)
                    Text("Higher values borrow more speech features from the target. At 0% the voice model still converts your phrase.").font(.footnote)
                }.disabled(lab.busy)
                Section("Trained voice") {
                    Button("Import trained model",systemImage:"folder") { target = true; picking = true }
                    Text("Select your own VoiceShift 7 .onnx file. Import trusted models only. The voice is available until you clear or leave the app.").font(.footnote)
                }.disabled(lab.busy)
                Section("2   Your phrase") {
                    Picker("Next take", selection: $lab.duration) {
                        Text("5 seconds").tag(5)
                        Text("15 seconds").tag(15)
                    }.pickerStyle(.segmented)
                    Button("Record \(lab.duration) seconds", systemImage: "waveform") { lab.record() }
                    Button("Import phrase · up to \(lab.duration) seconds", systemImage: "folder") { target = false; picking = true }
                    if let take = lab.source { Text("\(take.count/22050) s · " + lab.diagnostics).font(.footnote) }
                    Toggle("Lift quiet syllables", isOn: $lab.lift)
                    Text("Convert again to apply changes. Lift raises softer sections by up to 6 dB before conversion.").font(.footnote)
                }.disabled(lab.busy)
                Section("3   Convert") {
                    Text("Compare voices on one take. The app reuses speech features until you change the input or clear it.").font(.footnote)
                    Button("Convert on iPhone", systemImage: "wand.and.stars") { lab.convert() }
                        .disabled(lab.voice.isEmpty || lab.source == nil)
                }.disabled(lab.busy)
                Section {
                    Button("Stop and clear all audio", role: .destructive) { lab.clear() }
                } footer: {
                    Text("Only converted speech plays. No uploads or saved profiles. Leaving the app clears audio and cached speech features. Voices adapted from Nekochu VCTK models. An active model operation can take a moment to stop.")
                }
            }.navigationTitle("VoiceShift 7")
        }
        .fullScreenCover(isPresented: $picking) {
            ReferencePicker { url in
                picking = false
                if let url { lab.load(url, target: target) }
            }
        }
        .onChange(of: phase) { _, next in if next == .background { lab.clear() } }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in lab.clear() }
    }
}
