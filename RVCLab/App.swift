import SwiftUI
import AVFoundation
import UniformTypeIdentifiers
import UIKit
import CryptoKit
private final class DownloadMeter: NSObject,URLSessionDownloadDelegate,@unchecked Sendable {
    let update:@Sendable (Int64)->Void
    init(_ f:@escaping @Sendable (Int64)->Void){ update=f }
    func urlSession(_ session:URLSession,downloadTask:URLSessionDownloadTask,didFinishDownloadingTo location:URL){}
    func urlSession(_ session:URLSession,downloadTask:URLSessionDownloadTask,didWriteData bytesWritten:Int64,totalBytesWritten:Int64,totalBytesExpectedToWrite:Int64){
        if totalBytesWritten/4000000 != (totalBytesWritten-bytesWritten)/4000000 {update(totalBytesWritten)}
    }
}
@MainActor private final class Pack:ObservableObject {
    static let root=URL.applicationSupportDirectory.appendingPathComponent("XVC-1200-v1",isDirectory:true)
    @Published var ready=RVCEngine.names.allSatisfy { FileManager.default.fileExists(atPath:Pack.root.appendingPathComponent($0+".onnx").path) }
    @Published var info="Wi-Fi recommended · allow 3 GB free. Keep this screen open."
    @Published var active=false
    private var task:Task<Void,Never>?
    func cancel(){task?.cancel()}
    func install(){
        guard !active else {return}
        active=true
        task=Task {
            defer {active=false}
            do{
                var root=Self.root
                try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true)
                var attr=URLResourceValues()
                attr.isExcludedFromBackup=true
                try root.setResourceValues(attr)
                let data=try Data(contentsOf:Bundle.main.bundleURL.appendingPathComponent("hashes.json"))
                let hashes=try JSONDecoder().decode([String:String].self,from:data)
                for (i,name) in RVCEngine.names.enumerated(){
                    try Task.checkCancellation()
                    let file=name+".onnx", dest=root.appendingPathComponent(file)
                    if FileManager.default.fileExists(atPath:dest.path){continue}
                    let label="File \(i+1) of 5"
                    info=label+" · connecting"
                    let meter=DownloadMeter { bytes in
                        Task { @MainActor in if self.active && self.info.hasPrefix(label) { self.info=label+" · \(bytes/1000000) MB" } }
                    }
                    let url=URL(string:"https://huggingface.co/JohnBlvck/FluffyVoices/resolve/5a88e1c317324f2cf34bfc047e17ef06350eef80/"+file)!
                    let (tmp,response)=try await URLSession.shared.download(from:url,delegate:meter)
                    guard (response as? HTTPURLResponse)?.statusCode==200 else {throw XError("Download unavailable. Retry on Wi-Fi.")}
                    info="Checking "+label
                    let digest=try await Task.detached {
                        let handle=try FileHandle(forReadingFrom:tmp)
                        defer {try? handle.close()}
                        var hash=SHA256()
                        while let block=try handle.read(upToCount:4194304), !block.isEmpty {hash.update(data:block)}
                        return hash.finalize().map{String(format:"%02x",$0)}.joined()
                    }.value
                    guard digest==hashes[file] else {throw XError("Model verification failed. Retry setup.")}
                    try FileManager.default.moveItem(at:tmp,to:dest)
                }
                ready=true
                info="Ready"
            }catch{info="Setup stopped. Completed files kept. "+error.localizedDescription}
        }
    }
}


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
        requested = seconds * 16000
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
        guard let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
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
    @Published var duration = 5
    @Published var reference: [Float]?
    @Published var referenceName = ""
    private var model: RVCEngine?
    @Published var lift = false
    @Published var full = true
    @Published var multi = true
    @Published var diagnostics = ""
    @Published var source: [Float]?
    @Published var audio: [Float]?
    @Published var result = ""
    @Published var route = ""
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
        closeAudio()
        reference = nil; referenceName = ""
        source = nil
        model = nil
        audio = nil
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
        status = target ? "Reading reference…" : "Reading phrase…"
        task = Task {
            defer { if id == generation { busy = false } }
            do {
                let values = try await Task.detached(priority: .userInitiated) {
                    defer {
                        let tmp = FileManager.default.temporaryDirectory.resolvingSymlinksInPath().path + "/"
                        if url.resolvingSymlinksInPath().path.hasPrefix(tmp) { try? FileManager.default.removeItem(at: url) }
                    }
                    return try VoiceProfile.fromFile(url, phrase: !target, seconds: length)
                }.value
                guard generation == id else { return }
                if target {
                    reference = values
                    referenceName = url.lastPathComponent
                    audio = nil; result = ""
                    status = "Reference ready"
                    return
                }
                source = values
                diagnostics = "From Files · " + url.lastPathComponent
                audio = nil
                result = ""
                status = "Phrase ready"
            } catch { if id == generation { status = error.localizedDescription } }
        }
    }
    func record() {
        guard !busy else { return }
        generation = UUID()
        audio = nil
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
        guard !busy, let source, let reference else { return }
        let dir = Pack.root
        let id = generation, boosted = lift, base = full
        let selected = multi ? reference : Array(reference.prefix(80000))
        if model == nil { model = try? RVCEngine(dir) }
        guard let runner = model else { status = "Cannot load model"; return }
        busy = true
        status = "Starting X-VC"
        audio = nil
        result = ""
        let job = Task.detached(priority: .userInitiated) {
            try runner.convert(source: boosted ? Levels.lift(source) : source, reference:selected,full:base) { stage in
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
                result = runner.report + "\n" + Levels.check(source,output)
                status = "Conversion ready"
            } catch { if generation == id { status = error.localizedDescription } }
        }
    }
    func listen(_ samples:[Float]?, _ label:String) {
        guard !busy, let samples else { return }
        status = label
        startPlayback(Array(samples.prefix(240000)))
    }
    func play() {
        guard !busy, let audio else { return }
        status = "Playing converted clip"
        startPlayback(audio)
    }
    private func startPlayback(_ preview: [Float]) {
        guard !preview.isEmpty,
              let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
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
    @StateObject private var pack = Pack()
    @StateObject private var lab = Lab()
    @State private var picking = false
    @State private var target = false
    var body: some View {
        NavigationStack {
            List {
                if !pack.ready {
                    Section("One-time setup") {
                        Text(pack.info)
                        if pack.active {
                            ProgressView()
                            Button("Cancel download") {pack.cancel()}
                        } else {
                            Button("Download X-VC models · 2.3 GB") {pack.install()}
                        }
                        Text("Downloads from Hugging Face. Your audio stays on this device.").font(.footnote)
                    }
                }
                Section {
                    HStack {
                        if lab.busy { ProgressView() }
                        Text(lab.status).font(.headline)
                    }
                    if !lab.result.isEmpty { Text(lab.result).monospacedDigit() }
                    if lab.reference != nil {
                        Button("Play reference · 5 s") { lab.listen(lab.reference.map { Array($0.prefix(80000)) }, "Playing reference") }.disabled(lab.busy)
                    }
                    if lab.source != nil {
                        Button("Play original clip") { lab.listen(lab.source, "Playing original") }.disabled(lab.busy)
                    }
                    if lab.audio != nil {
                        Button("Play converted clip", systemImage: "play.fill") { lab.play() }.disabled(lab.busy)
                    }
                } header: { Text("X-VC 1 · Compare audio") }
                Section("1   Target voice") {

                    Button("Import reference", systemImage: "folder") { target = true; picking = true }
                    if let voice = lab.reference {
                        Text(lab.referenceName).font(.caption)
                        if voice.count > 80000 {
                            Toggle("Use up to 8 seconds", isOn: $lab.multi)
                            Text(lab.multi ? "Using 8 seconds from two clear sections." : "Using one active 5-second section.").font(.caption)
                        }
                    }
                    Text("Choose a 10–30 second WAV or M4A of a single speaker who gave permission. The app skips sections with clipping or too little speech.").font(.footnote)
                }.disabled(lab.busy)
                Section("2   Your phrase") {
                    Picker("Next take", selection: $lab.duration) {
                        Text("5 seconds").tag(5)
                        Text("15 seconds").tag(15)
                    }.pickerStyle(.segmented)
                    Button("Record \(lab.duration) seconds", systemImage: "waveform") { lab.record() }
                    Button("Import phrase · up to \(lab.duration) seconds", systemImage: "folder") { target = false; picking = true }
                    if let take = lab.source { Text("\(take.count/16000) s · " + lab.diagnostics).font(.footnote) }
                    Toggle("Lift quiet syllables", isOn: $lab.lift)
                    Text("Convert again to apply changes. Lift raises softer sections by up to 6 dB before conversion.").font(.footnote)
                }.disabled(lab.busy)
                Section("3   Convert") {
                    Toggle("Smooth joins",isOn:$lab.full)
                    Text("Compare both settings on the same recording if you hear glitches. Keep the app open.").font(.footnote)
                    Button("Convert on iPhone", systemImage: "wand.and.stars") { lab.convert() }
                        .disabled(!pack.ready || lab.reference == nil || lab.source == nil)
                }.disabled(lab.busy)
                Section {
                    Button("Stop and clear all audio", role: .destructive) { lab.clear() }
                } footer: {
                    Text("No uploads or saved profiles. Leaving the app clears audio and cached speech features. X-VC · FluffyVoices Polish fine-tune. An active model operation can take a moment to stop.")
                }
            }.navigationTitle("VoiceShift X-VC")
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
