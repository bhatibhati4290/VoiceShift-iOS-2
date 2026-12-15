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
    case custom = "Custom"
    case india = "India"
    case us = "US"
    case nova = "Nova"
    case rowan = "Rowan"
    case atlas = "Atlas"
    case hana = "Hana"
    case miles = "Miles"
    case theo = "Theo"
    case iris = "Iris"
    case lena = "Lena"
    case bass = "Bass"
    case velvet = "Velvet"
    case amber = "Amber"
    case noir = "Noir"
    case evan = "Evan"
    case kai = "Kai"
    case maya = "Maya"
    case elle = "Elle"
    var title: String {
        if self == .evan || self == .kai || self == .miles || self == .theo { return rawValue + " · male" }
        if self == .maya || self == .elle || self == .iris || self == .lena { return rawValue + " · female" }
        return self == .amber ? "Amber · soft female" : self == .noir ? "Noir · smoky female" : self == .bass ? "Bass · deep male" : self == .velvet ? "Velvet · warm female" : rawValue }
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

    static func exampleSamples() throws -> [Float] {
        guard let url = Bundle.main.url(forResource: "Demo", withExtension: "f32") else { throw ProbeError.invalidAudio }
        let bytes = try Data(contentsOf: url)
        guard bytes.count == frames * 4 else { throw ProbeError.invalidAudio }
        var result = [Float](repeating: 0, count: frames)
        _ = result.withUnsafeMutableBytes { bytes.copyBytes(to: $0) }
        return prepareSpeech(result)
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

private func render(_ samples: [Float], input: SpeechLevel, voice: Voice, percent: Int, profile: Data?, balanced: Bool) throws -> Take {
    let gain = input.gain(target: 0.055, limit: 5)
    let scaled = samples.map { $0 * gain }
    let padded = scaled + [Float](repeating: 0, count: modelFrames - frames)
    let converted = try NeuralVoiceEngine(sampleCount: modelFrames).convert(padded, preset: voice.rawValue, amount: Float(percent)/100, custom: profile)
    let result = Array(converted.prefix(frames))
    guard result != scaled, result != samples else { throw ProbeError.invalidAudio }
    if !balanced { return try Take(result) }
    return try Take(VoiceBalance.process(BurstControl.apply(result, source: scaled), preset: voice.rawValue))
}

// The tap only copies channel zero. Resampling and inference happen after capture.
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

@MainActor private final class Probe: ObservableObject {
    @Published var balanced = true
    @Published private var temporaryStrength = 65.0
    private func strengthKey(_ id: UUID) -> String { "voice.strength." + id.uuidString }
    private var preferenceKey: String? {
        if voice == .custom { return selectedID.map { strengthKey($0) } }
        return "voice.strength." + voice.rawValue
    }
    var strength: Double {
        get {
            guard let key = preferenceKey else { return temporaryStrength }
            let value = UserDefaults.standard.double(forKey: key)
            return (10...100).contains(value) ? value : 65
        }
        set {
            guard let key = preferenceKey else { temporaryStrength = newValue; return }
            objectWillChange.send()
            UserDefaults.standard.set(newValue, forKey: key)
        }
    }
    var percent: Int { Int(strength.rounded()) }
    @Published private(set) var profile: Data?
    @Published private(set) var library = [NamedVoice]()
    @Published private(set) var selectedID: UUID?
    @Published var profileError = ""
    var activeName: String { library.first(where: { $0.id == selectedID })?.name ?? "Unsaved custom" }
    var displayName: String { voice == .custom ? activeName : voice.title }
    private static var profileURL: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("custom.voice")
    }
    private var readable = true
    init() {
        guard FileManager.default.fileExists(atPath: Self.profileURL.path) else { return }
        do {
            library = try NamedVoice.read(Data(contentsOf: Self.profileURL))
            if let first = library.first { select(first) }
        } catch {
            readable = false
            profileError = "Cannot read your saved voices. Saving is disabled to protect them."
        }
    }
    private func persist(_ next: [NamedVoice]) throws {
        guard readable else { throw ProfileFailure.invalid }
        var folder = Self.profileURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var flags = URLResourceValues()
        flags.isExcludedFromBackup = true
        try folder.setResourceValues(flags)
        if next.isEmpty { try FileManager.default.removeItem(at: Self.profileURL) }
        else { try JSONEncoder().encode(next).write(to: Self.profileURL, options: [.atomic, .completeFileProtection]) }
        library = next
    }
    func saveProfile(_ input: String) {
        guard let profile else { return }
        let name = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard (1...40).contains(name.count), !library.contains(where: { $0.id != selectedID && $0.name.localizedCaseInsensitiveCompare(name) == .orderedSame }) else {
            profileError = "Choose a unique name of 1–40 characters."
            return
        }
        let item = NamedVoice(id: selectedID ?? UUID(), name: name, data: profile)
        do {
            try persist([item] + library.filter { $0.id != item.id })
            if selectedID == nil { UserDefaults.standard.set(temporaryStrength, forKey: strengthKey(item.id)) }
            selectedID = item.id
            profileError = ""
            importMessage = "Saved on this phone as " + name
        } catch { profileError = "Could not save the voice." }
    }
    func removeProfile() {
        do {
            if let id = selectedID { try persist(library.filter { $0.id != id }); UserDefaults.standard.removeObject(forKey: strengthKey(id)) }
            if voice == .custom { voice = .nova }
            profile = nil
            selectedID = nil
            takes = takes.filter { !$0.key.hasPrefix(Voice.custom.rawValue) }
            importMessage = ""
            profileError = ""
            status = "Custom profile cleared."
        } catch { profileError = "Could not delete the saved profile." }
    }
    func select(_ item: NamedVoice) {
        useProfile(item.data)
        selectedID = item.id
    }
    func useProfile(_ bytes: Data) {
        profile = bytes
        temporaryStrength = 65
        selectedID = nil
        profileError = ""
        importMessage = ""
        takes = takes.filter { !$0.key.hasPrefix(Voice.custom.rawValue) }
        voice = .custom
        status = "Custom voice ready. Record a phrase or use your current take."
    }
    @Published var importMessage = ""
    @Published var importing = false
    func importVoice(_ url: URL) {
        guard !busy else { return }
        busy = true
        importing = true
        importMessage = "Reading " + url.lastPathComponent + "…"
        status = "Building voice profile…"
        let id = generation
        task = Task {
            defer { if generation == id { busy = false; importing = false } }
            do {
                let bytes = try await Task.detached(priority: .userInitiated) {
                    defer {
                        let tmp = FileManager.default.temporaryDirectory.resolvingSymlinksInPath().path + "/"
                        if url.resolvingSymlinksInPath().path.hasPrefix(tmp) {
                            try? FileManager.default.removeItem(at: url)
                        }
                    }
                    return try VoiceProfile.fromFile(url)
                }.value
                guard generation == id else { return }
                useProfile(bytes)
                importMessage = "Imported " + url.lastPathComponent + ". Custom selected. Tap Save to keep the profile."
            } catch {
                if generation == id {
                    importMessage = "Import failed. " + error.localizedDescription + " Try a downloaded PCM WAV or M4A in On My iPhone."
                    status = importMessage
                }
            }
        }
    }
    @Published var status = "Ready"
    @Published var busy = false
    @Published var micDB: Int?
    @Published var voice: Voice = .nova
    @Published private var takes = [String: Take]()
    @Published private var signal: [Float]?
    var hasTake: Bool { signal != nil }
    var key: String { voice.rawValue + String(percent) + (balanced ? "B" : "A") }
    var preview: Take? { takes[key] }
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
        if importing { importing = false; importMessage = "Import interrupted. Choose the file again." }
        signal = nil
        generation = UUID()
        task?.cancel()
        closeAudio()
        busy = false
        micDB = nil
        takes.removeAll()
        route = ""
        status = "Ready"
    }

    func record(reference: Bool = false) {
        guard !busy else { return }
        if reference { generation = UUID() } else { reset() }
        let seconds = reference ? 15 : 5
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
                    if clip.complete.wait(timeout: .now()) == .success { break }
                    if tick == ticks - 1 { throw ProbeError.capture }
                }
                closeAudio()
                let raw = try clip.window()
                if reference {
                    status = "Building voice profile…"
                    let bytes = try await Task.detached(priority: .userInitiated) {
                        try VoiceProfile.extract(raw)
                    }.value
                    if generation == id { useProfile(bytes) }
                    return
                }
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
                signal = samples
                try await convert(samples, id: id)
                if id == generation && rawLevel.peak >= 0.99 { status = "Ready · Input may be clipped. Speak more softly." }
            } catch NeuralVoiceEngine.EngineError.missingModel {
                if id == generation { status = "Microphone works. No model installed." }
            } catch {
                if id == generation { status = error.localizedDescription }
            }
        }
    }

    func play(example: Bool = false) {
        guard !busy else { return }
        if example {
            let id = generation, option = voice, amount = percent
            let custom = option == .custom ? profile : nil, useBalance = balanced
            busy = true
            status = "Converting example…"
            task = Task {
                do {
                    let demo = try await Task.detached(priority: .userInitiated) {
                        let signal = try Take.exampleSamples()
                        return try render(signal, input: SpeechLevel(signal), voice: option, percent: amount, profile: custom, balanced: useBalance)
                    }.value
                    guard generation == id else { return }
                    startPlayback(demo.audio)
                } catch { if generation == id { busy = false; status = "Example unavailable." } }
            }
            return
        }
        let take = preview
        guard let preview = take?.audio else { status = "Clip unavailable"; return }
        startPlayback(preview)
    }

    private func convert(_ samples: [Float], id: UUID) async throws {
        let option = voice, amount = percent, target = key
        let custom = option == .custom ? profile : nil, useBalance = balanced
        if option == .custom && custom == nil { throw ProfileFailure.missing }
        status = "Converting · " + option.title
        let take = try await Task.detached(priority: .userInitiated) {
            try autoreleasepool { try render(samples, input: SpeechLevel(samples), voice: option, percent: amount, profile: custom, balanced: useBalance) }
        }.value
        guard generation == id else { return }
        if takes.count >= 12 { takes.removeAll() }
        takes[target] = take
        status = "Ready"
    }

    func listen() {
        guard !busy, let samples = signal else { return }
        if preview != nil { play(); return }
        busy = true
        let id = generation
        task = Task {
            do {
                try await convert(samples, id: id)
                guard id == generation else { return }
                busy = false
                play()
            } catch {
                if id == generation { busy = false; status = "Conversion failed. No audio played." }
            }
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
                    self.status = "Ready"
                }
            }
            node.play()
        } catch { closeAudio(); busy = false; status = "Playback unavailable" }
    }
}

struct ContentView: View {
    @State private var choosingFile = false
    @State private var confirmDelete = false
    @State private var naming = false
    @State private var name = ""
    @State private var voices = false
    @State private var pending: NamedVoice?
    @State private var discard = false
    @StateObject private var probe = Probe()
    @Environment(\.scenePhase) private var phase
    private var voiceList: some View {
            List {
                if probe.profile != nil && probe.selectedID == nil {
                    Section("Preview") {
                        Button("Unsaved custom") { probe.voice = .custom; voices = false }
                    }
                }
                if !probe.library.isEmpty {
                    Section("Saved on this phone") {
                        ForEach(probe.library) { item in
                            Button {
                                if probe.profile != nil && probe.selectedID == nil { pending = item; discard = true }
                                else { probe.select(item); voices = false }
                            } label: {
                                HStack {
                                    Text(item.name)
                                    Spacer()
                                    if probe.voice == .custom && item.id == probe.selectedID { Image(systemName: "checkmark") }
                                }
                            }
                        }
                    }
                }
                Section("Presets") {
                    ForEach(Voice.allCases.filter { $0 != .custom }, id: \.self) { option in
                        Button { probe.voice = option; voices = false } label: {
                            HStack {
                                Text(option.title)
                                Spacer()
                                if probe.voice == option { Image(systemName: "checkmark") }
                            }
                        }
                    }
                }
            }
            .listStyle(.plain)
            .navigationTitle("Choose a voice")
            .navigationBarTitleDisplayMode(.inline)
            .confirmationDialog("Discard the unsaved preview?", isPresented: $discard, titleVisibility: .visible) {
                Button("Discard and switch", role: .destructive) {
                    if let item = pending { probe.select(item); voices = false }
                }
            }
    }
    var body: some View {
        NavigationStack {
            List {
                Section("Direct · V13") {
                    Button { voices = true } label: {
                        HStack { Text(probe.displayName); Spacer(); Image(systemName: "chevron.right") }
                    }
                    Stepper("Conversion · \(probe.percent)%", value: $probe.strength, in: 10...100, step: 1)
                    Slider(value: $probe.strength, in: 10...100, step: 1).accessibilityLabel("Conversion strength")
                    Text("Each saved voice and preset remembers its strength.").font(.footnote)
                    Picker("Converted playback", selection: $probe.balanced) {
                        Text("A · Model only").tag(false)
                        Text("B · Balanced").tag(true)
                    }.pickerStyle(.segmented)
                    Text("Both play converted speech. B adds volume spike control and bass correction on selected voices.").font(.footnote)
                    Button("Play example · " + probe.displayName) { probe.play(example: true) }
                }.disabled(probe.busy)
                Section("Custom voice") {
                    Text("Reimport older samples to rebuild their profile. Use your own voice or a speaker who gave permission. Choose a clean 10–30 second clip with one speaker and no music. Longer files use the first 30 seconds.").font(.footnote)
                    Button("Import audio from Files") { probe.importMessage = ""; choosingFile = true }
                    if probe.importing { ProgressView() }
                    if !probe.importMessage.isEmpty { Text(probe.importMessage).font(.callout) }
                    Button("Record 15-second reference") { probe.record(reference: true) }
                    if probe.profile != nil {
                        Text(probe.activeName).font(.headline)
                        Button(probe.selectedID == nil ? "Save with a name" : "Rename voice") {
                            name = probe.selectedID == nil ? "" : probe.activeName
                            naming = true
                        }
                        Button(probe.selectedID == nil ? "Discard preview" : "Delete " + probe.activeName, role: .destructive) { confirmDelete = true }
                    }
                    if !probe.profileError.isEmpty { Text(probe.profileError).foregroundStyle(.red) }
                    Text("The app only saves a voice profile if you choose Save. Files supplies a temporary copy for processing.").font(.footnote)
                }.disabled(probe.busy)
                Section("Compare one recording") {
                    Text(probe.status)
                    Button(probe.hasTake ? "Replace recording · 5 s" : "Record 5 seconds") { probe.record() }.disabled(probe.busy)
                    if probe.hasTake {
                        Button("Play my clip · " + probe.displayName) { probe.listen() }.disabled(probe.busy)
                        Text("Switch voice or strength and tap Play my clip again.").font(.footnote)
                    }
                    Button("Stop and clear take", role: .destructive) { probe.reset() }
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
                Section("Voice credits") {
                    Text("Miles, Theo, Iris, Lena, Evan, Kai, Maya and Elle use blended speaker profiles derived from LibriSpeech dev-clean by V. Panayotov, G. Chen, D. Povey and S. Khudanpur (OpenSLR 12, CC BY 4.0).").font(.footnote)
                    Link("LibriSpeech", destination: URL(string: "https://www.openslr.org/12/")!)
                    Link("CC BY 4.0", destination: URL(string: "https://creativecommons.org/licenses/by/4.0/")!)
                }
                Section("Local preview") {
                    Text("Speak Hindi, English or a mix. No transcription is needed. The presets change vocal tone, not the language. Only converted audio plays. The five-second input and converted versions stay in memory until you clear, replace, or background the app. No call audio is routed.")
                }
            }.navigationDestination(isPresented: $voices) { voiceList }
            .navigationTitle("VoiceShift Direct").navigationBarTitleDisplayMode(.inline)
        }
        .fullScreenCover(isPresented: $choosingFile) {
            ReferencePicker { url in
                choosingFile = false
                if let url { probe.importVoice(url) }
                else { probe.importMessage = "No file selected." }
            }
        }
        .alert("Name your voice", isPresented: $naming) {
            TextField("Voice name", text: $name)
            Button("Save") { probe.saveProfile(name) }
            Button("Cancel", role: .cancel) {}
        }
        .confirmationDialog("Remove " + probe.activeName + "?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Remove", role: .destructive) { probe.removeProfile() }
        }
        .onChange(of: phase) { _, next in if next == .background { probe.reset() } }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in if !probe.importing { probe.reset() } }
    }
}
