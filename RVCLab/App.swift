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



// The tap owns one continuous sample-rate converter. Only 4 s of mono PCM can wait.
private final class LiveInput {
    let converter: AVAudioConverter
    let format: AVAudioFormat
    private let lock = NSLock()
    private var samples = [Float]()
    private var lost = 0
    private var failed = false
    private var end = 0.0
    init(_ source:AVAudioFormat, _ destination:AVAudioFormat) throws {
        guard let c = AVAudioConverter(from:source,to:destination) else { throw XError("Unsupported microphone") }
        converter = c
        format = destination
    }
    func tap() -> AVAudioNodeTapBlock {
        { [self] buffer, time in
            let duration = Double(buffer.frameLength)/buffer.format.sampleRate
            let stamp = time.isHostTimeValid ? AVAudioTime.seconds(forHostTime:time.hostTime)+duration : ProcessInfo.processInfo.systemUptime
            guard let out = AVAudioPCMBuffer(pcmFormat:format,frameCapacity:AVAudioFrameCount(duration*16000)+256) else { return }
            var sent = false
            var err:NSError?
            let state = converter.convert(to:out,error:&err) { _, status in
                if sent { status.pointee = .noDataNow; return nil }
                sent = true
                status.pointee = .haveData
                return buffer
            }
            lock.lock()
            defer { lock.unlock() }
            guard state != .error, let ptr = out.floatChannelData else { failed = true; return }
            samples.append(contentsOf:UnsafeBufferPointer(start:ptr[0],count:Int(out.frameLength)))
            end = stamp
            if samples.count > 64000 {
                lost += samples.count-64000
                samples.removeFirst(samples.count-64000)
            }
        }
    }
    func next(_ count:Int, step:Int) throws -> ([Float],Double,Int)? {
        lock.lock()
        defer { lock.unlock() }
        if failed { throw XError("Microphone resampling failed") }
        guard samples.count >= count else { return nil }
        let skip = (samples.count-count)/step*step
        let start = end-Double(samples.count-skip)/16000
        let result = Array(samples[skip..<skip+count])
        samples.removeFirst(skip+count)
        let drops = (lost+step-1)/step + skip/step
        lost = 0
        return (result,start,drops)
    }
}

@MainActor private final class Lab: ObservableObject {
    @Published var busy = false
    @Published var status = "Record or import a short phrase"
    @Published var duration = 5
    @Published var finish = Finish.hd
    @Published var longer = false
    @Published var neural = false
    @Published var srInfo = ""
    @Published var blend = false
    @Published var core = true
    @Published var fast = true
    private var conditioning = [Float]()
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



    @Published var phoneMic = true
    @Published var enhanced = true
    @Published var compare = true
    @Published var clips = [[Float]]()
    @Published var ioInfo = ""
    private var testRef = [Float]()
    private var testMix = false
    func offlineCheck() {
        guard !busy, clips.count == 3 else { return }
        if model == nil { model = try? RVCEngine(Bundle.main.bundleURL) }
        guard let runner = model else { status = "Model unavailable"; return }
        let x = clips[0], ref = testRef, mix = testMix, id = generation
        busy = true
        status = "Rendering the same five seconds offline…"
        let job = Task.detached(priority:.userInitiated) {
            let y = try runner.convert(source:x,reference:ref,blend:mix,core:true,fast:true){_ in}
            return Finish.hd.render(y,reference:ref)
        }
        worker = job
        task = Task {
            defer { if generation == id { busy = false; worker = nil } }
            do {
                let y = try await job.value
                guard generation == id else { return }
                clips.append(y)
                status = "Four clips ready"
            } catch { if generation == id { status = error.localizedDescription } }
        }
    }
    @Published var interval = 1600
    @Published var live = false
    @Published var armed = false
    @Published var stats = ""
    @Published var lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
    var headphones:Bool {
        let ports = session.currentRoute.outputs
        return !ports.isEmpty && ports.allSatisfy { [.headphones,.bluetoothA2DP,.bluetoothHFP,.bluetoothLE].contains($0.portType) }
    }
    func stopLive(_ reason:String = "Monitor stopped") {
        guard live else { return }
        generation = UUID()
        task?.cancel()
        if worker != nil || !armed { model = nil }
        worker?.cancel()
        worker = nil
        closeAudio()
        live = false
        armed = false
        busy = false
        status = reason
    }
    func prepareLive() {
        guard !busy, let reference else { return }
        let selected = multi ? reference : Array(reference.prefix(80000))
        let mix = blend && multi
        let id = UUID()
        generation = id
        busy = true
        live = true
        testRef = selected; testMix = mix; clips = []; ioInfo = ""
        result = ""
        stats = ""
        status = "Preparing voice and warming models…"
        task = Task {
            do {
                guard await AVAudioApplication.requestRecordPermission() else { throw XError("Allow microphone access in Settings") }
                guard generation == id else { return }
                let runner = try model ?? RVCEngine(Bundle.main.bundleURL)
                model = runner
                let start = ProcessInfo.processInfo.systemUptime
                let job = Task.detached(priority:.userInitiated) {
                    try runner.prepareVoice(selected,false,mix,true,true,{_ in})
                    return try runner.liveWindow(Array(selected.prefix(38400)))
                }
                worker = job
                _ = try await job.value
                guard generation == id else { return }
                worker = nil
                stats = runner.liveBackend + String(format:" · prepared in %.1f s",ProcessInfo.processInfo.systemUptime-start)
                status = "Ready · connect headphones and start"
                armed = true
            } catch { if generation == id { stopLive(error.localizedDescription) } }
        }
    }
    func startLive() {
        guard armed, let runner = model else { return }
        armed = false
        let id = generation
        do {
            try session.setCategory(.playAndRecord,mode:.measurement,options:phoneMic ? [.allowBluetoothA2DP] : [.allowBluetoothA2DP,.allowBluetooth])
            try session.setActive(true)
            if phoneMic {
                guard let builtIn = session.availableInputs?.first(where:{$0.portType == .builtInMic}) else { throw XError("iPhone mic unavailable. Try automatic input.") }
                try session.setPreferredInput(builtIn)
            } else { try session.setPreferredInput(nil) }
            guard headphones else { throw XError("Connect headphones first, then prepare again") }
            let node = engine.inputNode
            let sourceFormat = node.outputFormat(forBus:0)
            guard sourceFormat.sampleRate > 0, sourceFormat.channelCount > 0,
                  let format = AVAudioFormat(standardFormatWithSampleRate:16000,channels:1) else { throw XError("Microphone unavailable") }
            let routeNow = session.currentRoute
            ioInfo = (routeNow.inputs.first?.portName ?? "Mic") + " → " + (routeNow.outputs.first?.portName ?? "Headphones") + " · " + String(Int(sourceFormat.sampleRate)) + " Hz"
            let input = try LiveInput(sourceFormat,format)
            let output = AVAudioPlayerNode()
            engine.attach(output)
            engine.connect(output,to:engine.mainMixerNode,format:format)
            player = output
            node.installTap(onBus:0,bufferSize:1024,format:sourceFormat,block:input.tap())
            tapped = true
            try engine.start()
            status = "Listening · speak now"
            let step = interval*16
            let budget = Double(step)/16000
            let left = 34560-step
            let clock = ProcessInfo.processInfo
            task = Task {
                var dsp = MonitorDSP()
                var mic = [Float](), raw = [Float](), hd = [Float]()
                let ref = testRef
                let monitorHD = enhanced
                var resets = 0
                var first = true
                var total = 0, late = 0, dropped = 0, gaps = 0
                var until = 0.0
                var last = clock.systemUptime
                do {
                    while id == generation {
                        try Task.checkCancellation()
                        guard headphones, engine.isRunning else { throw XError("Audio route changed · monitor stopped") }
                        let count = first ? step+3840 : step
                        guard let (pcm,stamp,skip) = try input.next(count,step:step) else {
                            if clock.systemUptime-last > 5 { throw XError("No microphone data") }
                            try await Task.sleep(nanoseconds:10_000_000)
                            continue
                        }
                        if skip > 0 {
                            dropped += skip
                            dsp = MonitorDSP()
                            if clips.isEmpty { mic = []; raw = []; hd = [] }
                        }
                        let state = dsp
                        let begin = clock.systemUptime
                        let job = Task.detached(priority:.userInitiated) {
                            var filter = state
                            let frame = filter.push(pcm)
                            let wave = try runner.liveWindow(frame)
                            let pair = filter.join(wave,step:step,reference:ref)
                            return (filter,pair.0,pair.1)
                        }
                        let pair = try await withTaskCancellationHandler(operation: { try await job.value }, onCancel: { job.cancel() })
                        dsp = pair.0
                        guard generation == id else { return }
                        worker = nil
                        guard headphones, engine.isRunning,
                              let buf = AVAudioPCMBuffer(pcmFormat:format,frameCapacity:AVAudioFrameCount(step)),
                              let data = buf.floatChannelData?[0] else { throw XError("Check headphones and retry") }
                        buf.frameLength = AVAudioFrameCount(step)
                        let play = monitorHD ? pair.2 : pair.1
                        play.withUnsafeBufferPointer { data.update(from:$0.baseAddress!,count:step) }
                        if compare && clips.isEmpty {
                            mic += pcm
                            raw += pair.1
                            hd += pair.2
                            if hd.count >= 80640 {
                                clips = [Array(mic.prefix(80000)),Array(raw[640..<80640]),Array(hd[640..<80640])]
                            }
                        }
                        let now = clock.systemUptime
                        last = now
                        let cost = now-begin
                        total += 1
                        if cost > budget { late += 1 }
                        if !first && now > until+0.02 { gaps += 1 }
                        let restart = skip > 0 || until-now > 0.30
                        if restart { output.stop(); resets += 1; until = 0 }
                        let playAt = first || restart ? now+0.08 : max(now,until)
                        let delay = playAt-stamp+(first ? 0 : 0.24)+0.04+session.outputLatency
                        output.scheduleBuffer(buf,completionHandler:nil)
                        if first || restart {
                            output.play(at:AVAudioTime(hostTime:AVAudioTime.hostTime(forSeconds:playAt)))
                        }
                        until = playAt+budget
                        first = false
                        status = "Live · " + runner.liveBackend
                        stats = String(format:"Estimated delay %.2f s · compute %.2f / %.2f s\n%d chunks · %d late · %d dropped · %d estimated gaps\n%d queue resets",delay,cost,budget,total,late,dropped,gaps,resets)
                    }
                } catch { if id == generation { stopLive(error.localizedDescription) } }
            }
        } catch { stopLive(error.localizedDescription) }
    }

    func clear() {
        clips = []; testRef = []; ioInfo = ""
        live = false
        armed = false
        stats = ""
        worker?.cancel()
        worker = nil
        generation = UUID()
        task?.cancel()
        worker?.cancel()
        closeAudio()
        conditioning = []; reference = nil; referenceName = ""
        source = nil
        model = nil
        srInfo = ""; audio = nil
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
                    srInfo = ""; audio = nil; result = ""
                    status = "Reference ready"
                    return
                }
                source = values
                diagnostics = "From Files · " + url.lastPathComponent
                srInfo = ""; audio = nil
                result = ""
                status = "Phrase ready"
            } catch { if id == generation { status = error.localizedDescription } }
        }
    }
    func record() {
        guard !busy else { return }
        generation = UUID()
        srInfo = ""; audio = nil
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

    func convert(stress:Bool = false) {
        guard !busy, let source, let reference else { return }
        let dir = Bundle.main.bundleURL
        let id = generation, boosted = lift, base = full, extended = longer, mix = blend, useCore = core, speed = fast
        let selected = multi ? reference : Array(reference.prefix(80000))
        if model == nil { model = try? RVCEngine(dir) }
        guard let runner = model else { status = "Cannot load model"; return }
        busy = true
        status = "Starting X-VC"
        srInfo = ""; audio = nil
        result = ""
        let job = Task.detached(priority: .userInitiated) {
            try runner.convert(source: boosted ? Levels.lift(source) : source, reference:selected,full:base,longer:extended,blend:mix,core:useCore,fast:speed,stress:stress) { stage in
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
                conditioning = selected
                audio = output
                result = (stress ? "Throughput" : (speed ? "Fast" : "Standard")) + " · " + (extended ? "2400 / 1920 ms" : "2400 / 1600 ms") + " · " + runner.report + "\n" + Levels.check(source,output)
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
        status = "Playing " + finish.rawValue
        srInfo = ""
        let wave = finish.render(audio, reference:conditioning)
        guard neural, let runner = model else { startPlayback(wave); return }
        let id = generation
        status = "Enhancing to 48 kHz…"
        busy = true
        let job = Task.detached(priority:.userInitiated) {
            try runner.enhance(wave)
        }
        worker = job
        task = Task {
            do {
                let enhanced = try await job.value
                guard generation == id else { return }
                worker = nil
                srInfo = runner.enhancementReport
                status = "Playing " + finish.rawValue + " · 48 kHz"
                startPlayback(enhanced, rate:48000)
            } catch {
                if generation == id {
                    worker = nil
                    busy = false
                    status = "48 kHz failed. Disable FlashSR. " + error.localizedDescription
                }
            }
        }
    }
    private func startPlayback(_ preview: [Float], rate:Double = 16000) {
        guard !preview.isEmpty,
              let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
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


private struct MonitorWAV: FileDocument {
    static var readableContentTypes:[UTType] { [.wav] }
    var bytes = Data()
    init(configuration:ReadConfiguration) throws { bytes = configuration.file.regularFileContents ?? Data() }
    init(_ x:[Float]) {
        var d = Data()
        func tag(_ s:String) { d.append(contentsOf:s.utf8) }
        func put<T:FixedWidthInteger>(_ n:T) {
            var v = n.littleEndian
            withUnsafeBytes(of:&v){ d.append(contentsOf:$0) }
        }
        tag("RIFF"); put(UInt32(36+x.count*2)); tag("WAVEfmt ")
        put(UInt32(16)); put(UInt16(1)); put(UInt16(1)); put(UInt32(16000))
        put(UInt32(32000)); put(UInt16(2)); put(UInt16(16)); tag("data"); put(UInt32(x.count*2))
        for v in x { put(Int16(max(-1,min(1,v))*32767)) }
        bytes = d
    }
    func fileWrapper(configuration:WriteConfiguration) throws -> FileWrapper { FileWrapper(regularFileWithContents:bytes) }
}

struct ContentView: View {
    @State private var exportDoc:MonitorWAV?
    @State private var exporting = false
    @State private var filename = ""
    private let labels = ["Microphone","Live raw","Live HD","Offline HD"]
    private var comparisons:some View {
        Section("Compare the same five seconds") {
            ForEach(lab.clips.indices,id: \.self) { i in
                HStack {
                    Button(labels[i],systemImage:"play.fill") { lab.listen(lab.clips[i],labels[i]) }
                    Spacer()
                    Button("WAV") {
                        filename = "XVC7-" + labels[i]
                        exportDoc = MonitorWAV(lab.clips[i])
                        exporting = true
                    }
                }.buttonStyle(.borderless)
            }
            if lab.clips.count == 3 {
                Button("Render offline HD comparison") { lab.offlineCheck() }
            }
            Text("Live clips are captured before headphone playback. WAV saves only the selected clip.").font(.caption)
        }.disabled(lab.busy)
    }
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
                    if !lab.result.isEmpty {
                        Text(lab.result.components(separatedBy:"\nLoad + run").first ?? lab.result).monospacedDigit()
                        if !lab.srInfo.isEmpty { Text(lab.srInfo).font(.caption) }
                        DisclosureGroup("Full timing and diagnostics") {
                            Text(lab.result).font(.caption.monospacedDigit()).textSelection(.enabled)
                        }
                    }
                    if lab.reference != nil {
                        Button("Play reference · 5 s") { lab.listen(lab.reference.map { Array($0.prefix(80000)) }, "Playing reference") }.disabled(lab.busy)
                    }
                    if lab.source != nil {
                        Button("Play original clip") { lab.listen(lab.source, "Playing original") }.disabled(lab.busy)
                    }
                    if lab.audio != nil {
                        Toggle("FlashSR · neural 48 kHz",isOn:$lab.neural).disabled(lab.busy)
                        Picker("Sound",selection:$lab.finish) {
                            ForEach(Finish.allCases,id: \.rawValue) { f in Text(f.rawValue).tag(f) }
                        }.pickerStyle(.segmented).disabled(lab.busy)
                        Text("Original is the raw conversion. HD adjusts treble using your reference. Switch after playback without converting again.").font(.caption)
                        Button("Play " + lab.finish.rawValue, systemImage: "play.fill") { lab.play() }.disabled(lab.busy)
                    }
                } header: { Text("X-VC 7 · Voice monitor and offline preview") }
                Section("1   Target voice") {

                    Button("Import reference", systemImage: "folder") { target = true; picking = true }
                    if let voice = lab.reference {
                        Text(lab.referenceName).font(.caption)
                        if voice.count > 80000 {
                            Toggle("Use up to 8 seconds", isOn: $lab.multi)
                            if lab.multi { Toggle("Blend speaker profiles · experimental", isOn:$lab.blend) }
                            Text(lab.multi ? "Using one continuous 8-second section." : "Using one active 5-second section.").font(.caption)
                        }
                    }
                    Text("Choose a 10–30 second WAV or M4A of a single speaker who gave permission. The app skips sections with clipping or too little speech.").font(.footnote)
                }.disabled(lab.busy)
                Section("Live monitor · headphones required") {
                    if lab.lowPower { Text("Low Power Mode can cause gaps. Turn it off for live tests.").foregroundStyle(.orange) }
                    Toggle("Prefer iPhone microphone",isOn:$lab.phoneMic).disabled(lab.busy)
                    Toggle("Monitor in HD",isOn:$lab.enhanced).disabled(lab.busy)
                    Toggle("Keep first 5 s in memory for comparison",isOn:$lab.compare).disabled(lab.busy)
                    Picker("Output interval",selection:$lab.interval) {
                        Text("1.60 s").tag(1600)
                        Text("1.20 s").tag(1200)
                        Text("1.04 s").tag(1040)
                    }.pickerStyle(.segmented).disabled(lab.busy)
                    if lab.live {
                        if lab.armed { Button("Start microphone",systemImage:"mic.fill") { lab.startLive() } }
                        Button("Stop monitor",role:.destructive) { lab.stopLive() }
                    } else {
                        Button("Prepare live voice",systemImage:"headphones") { lab.prepareLive() }
                            .disabled(lab.busy || lab.reference == nil)
                    }
                    if !lab.ioInfo.isEmpty { Text(lab.ioInfo).font(.caption).fixedSize(horizontal:false,vertical:true) }
                    if !lab.stats.isEmpty { Text(lab.stats).font(.caption.monospacedDigit()).lineLimit(nil).fixedSize(horizontal:false,vertical:true) }
                    if lab.live && !lab.clips.isEmpty { Text("Comparison ready · stop to review").font(.caption) }
                    Text("Start at low volume. Uses Fast and Core ML with level control and quiet-room noise suppression. Shorter intervals reuse the 2.4 s window. If you hear gaps, use 1.60 s. Delay includes estimated playback queue and output latency.").font(.caption)
                }
                if !lab.live && !lab.clips.isEmpty { comparisons }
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
                    Toggle("Fewer joins · experimental", isOn:$lab.longer)
                    Text("2,400 ms model. Keep 1,600 ms normally or 1,920 ms for fewer joins. Convert again to compare.").font(.caption)
                    Toggle("Fast · four threads and reuse models",isOn:$lab.fast)
                    Toggle("Native Core ML · FP16 codec",isOn:$lab.core)
                    Text("Compare with CPU on the same phrase. First use can take longer. Clear audio to release loaded models.").font(.caption)
                    Toggle("Smooth joins",isOn:$lab.full)
                    Text("Compare both settings on the same recording if you hear glitches. Keep the app open.").font(.footnote)
                    Button("Convert on iPhone", systemImage: "wand.and.stars") { lab.convert() }
                        .disabled(lab.reference == nil || lab.source == nil)
                    Button("Test 30 s of audio", systemImage:"timer") { lab.convert(stress:true) }
                        .disabled(!lab.fast || lab.reference == nil || lab.source == nil)
                    Text("Fast mode repeats the same windows without FlashSR. The test measures processing capacity, excluding microphone and playback delay. A mean below the budget is faster than real time.").font(.caption)
                }.disabled(lab.busy)
                Section {
                    Button("Stop and clear all audio", role: .destructive) { lab.clear() }
                } footer: {
                    Text("All models included. No uploads or saved profiles. Leaving the app clears audio and cached speech features. X-VC · Original X-VC converter and codec weights in FluffyVoices graphs. An active model operation can take a moment to stop.")
                }
            }.navigationTitle("VoiceShift X-VC 7")
        }
        .fileExporter(isPresented:$exporting,document:exportDoc,contentType:.wav,defaultFilename:filename) { outcome in
            exportDoc = nil
            if case .failure(let error) = outcome { lab.status = error.localizedDescription }
        }
        .fullScreenCover(isPresented: $picking) {
            ReferencePicker { url in
                picking = false
                if let url { lab.load(url, target: target) }
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: .NSProcessInfoPowerStateDidChange)) { _ in
            lab.lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.routeChangeNotification).receive(on: RunLoop.main)) { _ in
            if lab.live && !lab.armed && !lab.headphones && (lab.status.hasPrefix("Live") || lab.status.hasPrefix("Listening")) { lab.stopLive("Headphones disconnected") }
        }
        .onChange(of: phase) { _, next in if next == .background { lab.clear() } }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in lab.clear() }
    }
}
