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
        let skip = samples.count >= 5*count ? (samples.count-count)/step*step : 0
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
    @Published var status = "Choose your target voice"
    @Published var duration = 5
    let variants=["Baseline","Identity","Clarity"]
    @Published var shorter=false
    @Published var choice=0
    @Published var level:Double = -100
    @Published var gainDB:Double = 0
    private var originalRef=[Float]()
    func choose(_ index:Int) {
        do {
            let window=try VoiceProfile.referenceBlocks(originalRef,choice:index)
            reference=window;choice=index;vector=nil;clips=[];labels=[];stats=""
            status="Reference ready"
        } catch { status="Try another window · "+error.localizedDescription }
    }
    @Published var variant=1
    @Published var language=0
    let prompts=["क्या आप कल ठीक पाँच बजे स्टेशन पहुँच सकते हैं?","Please text me the exact time before you leave.","Kal meeting ke baad mujhe text kar dena, please."]
    @Published var reference:[Float]?
    @Published var referenceName = ""
    @Published var stats = ""
    @Published var clips = [[Float]]()
    @Published var labels = [String]()
    @Published var ioInfo = ""
    @Published var phoneMic = true
    private var model:TVTEngine?
    private var vector:[Float]?
    private var testRef = [Float](), conditioning = [Float]()
    private var srInfo=""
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



    @Published var live = false
    @Published var armed = false
    @Published var lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
    var headphones:Bool {
        let ports = session.currentRoute.outputs
        return !ports.isEmpty && ports.allSatisfy { [.headphones,.bluetoothA2DP,.bluetoothHFP,.bluetoothLE].contains($0.portType) }
    }
    func stopLive(_ reason:String = "Monitor stopped") {
        guard live else { return }
        generation = UUID()
        task?.cancel()
        model = nil
        worker?.cancel()
        worker = nil
        closeAudio()
        live = false
        armed = false
        busy = false
        status = reason
    }

    func prepare(_ monitor:Bool, replay:Bool=false, windows:Bool=false) {
        guard !busy, let ref=reference, monitor || (replay ? clips.count==2 : source != nil) else {return}
        let id=UUID()
        generation=id
        busy=true
        live=monitor
        status="Encoding voice and opening models…"
        let saved = replay ? clips : []
        let previous=labels, allRefs=originalRef
        let cached=vector, phrase=replay ? saved.first : source, mode=variant
        if !replay {stats=""; ioInfo=""; clips=[]; labels=[]}
        level = -100; gainDB=0
        let start=ProcessInfo.processInfo.systemUptime
        let dir=Bundle.main.bundleURL
        task=Task {
            do {
                if monitor {
                    let granted=await AVAudioApplication.requestRecordPermission()
                    guard granted else {throw XError("Allow microphone access in Settings")}
                }
                guard generation==id else {return}
                let job=Task.detached(priority:.userInitiated) { () throws -> ([Float],TVTEngine?,[[Float]]) in
                    let voice=try cached ?? TVTEngine.embed(dir,Array(ref.prefix(80000)))
                    try Task.checkCancellation()
                    if monitor {
                        let stream=try TVTEngine(dir,voice,mode)
                        for i in 0..<4 { _ = try stream.step(Array(ref[i*stream.block..<(i+1)*stream.block])) }
                        stream.reset()
                        return (voice,stream,[])
                    }
                    guard let phrase else {throw XError("Choose a phrase")}
                    var clips=[phrase]
                    let steady=SteadyInput.full(phrase)
                    if windows {
                        for n in 0..<3 {
                            try Task.checkCancellation()
                            let segment=try VoiceProfile.referenceBlocks(allRefs,choice:n)
                            let v=try TVTEngine.embed(dir,segment)
                            let stream=try TVTEngine(dir,v,0)
                            clips.append(Hybrid.offline(steady,try stream.convert(steady),clarity:false))
                        }
                    } else {
                        let runner=try TVTEngine(dir,voice,0)
                        let base=try runner.convert(steady)
                        clips.append(base)
                        clips.append(Hybrid.offline(steady,base,clarity:false))
                        clips.append(Hybrid.offline(steady,base,clarity:true))
                        clips.append(steady)
                    }
                    return (voice,nil,clips)
                }
                let answer=try await withTaskCancellationHandler(operation:{try await job.value},onCancel:{job.cancel()})
                guard generation==id else {return}
                vector=answer.0; model=answer.1
                if !replay {stats=String(format:"Ready in %.2f s",ProcessInfo.processInfo.systemUptime-start)}
                if monitor {
                    armed=true
                    status="Ready · connect headphones"
                } else {
                    let names=windows ? ["Best · Identity","First · Identity","Last · Identity"] : ["Test 3 baseline","Hybrid Identity","Hybrid Clarity","Adjusted input"]
                    labels=(replay ? previous : ["Source"])+names
                    clips=(replay ? saved : [answer.2[0]])+Array(answer.2.dropFirst())
                    status="Same phrase · comparison ready"
                    busy=false
                }
            } catch {
                if generation==id {busy=false;live=false;armed=false;status=error.localizedDescription}
            }
        }
    }
    func startLive() {
        guard armed, let runner = model else { return }
        armed = false
        let id = generation
        do {
            try session.setCategory(.playAndRecord,mode:.measurement,options:phoneMic ? [.allowBluetoothA2DP] : [.allowBluetoothA2DP,.allowBluetoothHFP])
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
            node.installTap(onBus:0,bufferSize:480,format:sourceFormat,block:input.tap())
            tapped = true
            try engine.start()
            status = "Listening · speak now"
            let clock=ProcessInfo.processInfo
            let label=variants[variant], selected=variant
            let block=runner.block
            let budget=Double(block)/16000
            let reserve=shorter ? 0.045 : 0.10
            task=Task {
                var frames=0,late=0,gaps=0,dropped=0
                var total=0.0,worst=0.0,until=0.0,origin=0.0
                var sent=0
                var last=clock.systemUptime
                var mic=[Float](),converted=[Float]()
                var gain=VoiceGain(), steady=SteadyInput(), detail=Hybrid(), pending=[[Float]]()
                var began=false
                do {
                    while generation==id {
                        try Task.checkCancellation()
                        guard headphones,engine.isRunning else {throw XError("Monitor stopped · check audio route")}
                        guard let (pcm,stamp,skip)=try input.next(block,step:block) else {
                            if clock.systemUptime-last>5 {throw XError("No microphone data")}
                            try await Task.sleep(nanoseconds:4_000_000)
                            continue
                        }
                        if skip>0 {
                            dropped+=skip;output.stop();began=false;sent=0;origin=0
                            mic=[];converted=[];gain=VoiceGain();steady=SteadyInput();detail=Hybrid();pending=[]
                        }
                        if origin==0 {origin=stamp}
                        if clips.isEmpty {mic+=pcm}
                        let samples=steady.apply(pcm)
                        if selected>0 {pending.append(samples)}
                        level=VoiceGain.db(VoiceGain.level(pcm))
                        gainDB=VoiceGain.db(steady.gain)
                        let start=clock.systemUptime
                        let job=Task.detached(priority:.userInitiated) {
                            if skip>0 {runner.reset()}
                            return try runner.step(samples)
                        }
                        var wave=try await withTaskCancellationHandler(operation:{try await job.value},onCancel:{job.cancel()})
                        guard generation==id else {return}
                        last=clock.systemUptime
                        
                        if wave.isEmpty {continue}
                        if selected>0 {
                            guard let aligned=pending.first, aligned.count==wave.count else {throw XError("Alignment error")}
                            wave=detail.render(aligned,wave,clarity:selected==2)
                            pending.removeFirst()
                        }
                        last=clock.systemUptime
                        let cost=last-start
                        frames+=1;total+=cost;worst=max(worst,cost)
                        if cost>budget {late+=1}
                        guard headphones,engine.isRunning,
                              let buf=AVAudioPCMBuffer(pcmFormat:format,frameCapacity:AVAudioFrameCount(wave.count)),
                              let data=buf.floatChannelData?[0] else {throw XError("Output unavailable")}
                        buf.frameLength=AVAudioFrameCount(wave.count)
                        wave.withUnsafeBufferPointer {data.update(from:$0.baseAddress!,count:wave.count)}
                        if clips.isEmpty {
                            converted+=wave
                            if converted.count>=80000 && mic.count>=80000 {
                                labels=["Microphone","Live "+label]
                                clips=[Array(mic.prefix(80000)),Array(converted.prefix(80000))]
                                converted=[];mic=[]
                            }
                        }
                        let now=clock.systemUptime
                        if began && now>until+0.01 {gaps+=1;output.stop();began=false}

                        let playAt=began ? max(until,now):now+reserve
                        let delay=playAt-origin-Double(sent)/16000+session.outputLatency
                        output.scheduleBuffer(buf,completionHandler:nil)
                        if !began {
                            output.play(at:AVAudioTime(hostTime:AVAudioTime.hostTime(forSeconds:playAt)))
                            began=true
                        }
                        until=playAt+Double(wave.count)/16000
                        sent+=wave.count
                        status="Live · "+label
                        stats=String(format:"Estimated delay %.0f ms\nMean %.0f · worst %.0f ms / %.0f ms\n%d blocks · %d late · %d skipped · %d estimated gaps",1000*delay+(selected>0 ? 10 : 0),1000*total/Double(frames),1000*worst,1000*budget,frames,late,dropped,gaps)
                    }
                } catch { if id==generation {stopLive(error.localizedDescription)} }
            }
        } catch {stopLive(error.localizedDescription)}
    }
    func clear() {
        vector=nil; labels=[]; clips = []; testRef = []; ioInfo = ""
        live = false
        armed = false
        stats = ""
        worker?.cancel()
        worker = nil
        generation = UUID()
        task?.cancel()
        worker?.cancel()
        closeAudio()
        originalRef=[]; choice=0; conditioning = []; reference = nil; referenceName = ""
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
                    let window=try VoiceProfile.referenceBlocks(values)
                    originalRef=values; choice=0
                    vector=nil; clips=[]; labels=[]; reference = window
                    referenceName = url.lastPathComponent
                    srInfo = ""; audio = nil; result = ""
                    status = "Reference ready"
                    return
                }
                clips=[]; labels=[]; source = values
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
                    clips=[]; labels=[]; source = sample
                    let peak = raw.reduce(Float.zero) { max($0,abs($1)) }
                    let timing = clip.timed < 2 ? "Timing unavailable" : "\(clip.gaps) timestamp breaks"
                    diagnostics = route + String(format: " · peak %.1f dBFS · ",20*log10(max(peak,0.00001))) + timing
                }
                status = "Recording ready"
            } catch { if id == generation { status = error.localizedDescription } }
        }
    }

    func listen(_ samples:[Float]?, _ label:String) {
        guard !busy, let samples else { return }
        status = label
        startPlayback(Array(samples.prefix(240000)))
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
    private var comparisons:some View {
        Section("Listen and export") {
            if let input=lab.clips.first {Text(SteadyInput.summary(input)).font(.caption.monospacedDigit())}
            ForEach(lab.clips.indices,id: \.self) { i in
                HStack {
                    Button(lab.labels[i],systemImage:"play.fill") { lab.listen(lab.clips[i],lab.labels[i]) }
                    Spacer()
                    Button("WAV") {
                        filename = "TVTSyn-T3-" + lab.labels[i]
                        exportDoc = MonitorWAV(lab.clips[i])
                        exporting = true
                    }
                }.buttonStyle(.borderless)
                if i>0 && lab.labels[i] != "Adjusted input" { Text(VoiceGain.report(lab.clips[0],lab.clips[i])).font(.caption.monospacedDigit()) }
            }
            if lab.labels.first=="Microphone" && lab.clips.count==2 {
                Button("Compare same mic clip offline"){lab.prepare(false,replay:true)}
            }
            Text("Both hybrids retain source information. Clarity keeps your pitch. Dips are estimates.").font(.caption)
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
                    if lab.busy { ProgressView() }
                    Text(lab.status).font(.headline).fixedSize(horizontal:false,vertical:true)
                    if !lab.stats.isEmpty { Text(lab.stats).font(.caption.monospacedDigit()).fixedSize(horizontal:false,vertical:true) }
                    if !lab.ioInfo.isEmpty { Text(lab.ioInfo).font(.caption) }
                    if lab.live {
                        if !lab.armed {
                            ProgressView(value:min(1,max(0,(lab.level+70)/70)))
                            Text(String(format:"Mic %.0f dBFS · Gain %+.1f dB",lab.level,lab.gainDB)).font(.caption.monospacedDigit())
                        }
                        if lab.armed { Button("Start microphone",systemImage:"mic.fill") { lab.startLive() } }
                        if !lab.clips.isEmpty { Text("Five seconds saved in memory").font(.caption) }
                        Button("Stop monitor",role:.destructive) {lab.stopLive()}
                    }
                }
                Section("1   Target voice") {
                    Button("Import reference",systemImage:"folder"){target=true; picking=true}
                    if let ref=lab.reference {
                        Picker("Reference window",selection:Binding(get:{ lab.choice },set:{ lab.choose($0) })) {
                            Text("Best").tag(0)
                            Text("First 5 s").tag(1)
                            Text("Last 5 s").tag(2)
                        }.pickerStyle(.segmented)
                        Text(lab.referenceName).font(.caption)
                        Button("Listen to reference"){lab.listen(ref,"Reference")}
                    }
                    Text("Choose 10–30 seconds of clean speech you have permission to use. The app selects a clean 5-second window for the voice profile.").font(.footnote)
                }.disabled(lab.busy)
                Section("2   Same phrase comparison") {
                    Picker("Practice phrase",selection:$lab.language) {
                        Text("Hindi").tag(0)
                        Text("English").tag(1)
                        Text("Hinglish").tag(2)
                    }.pickerStyle(.segmented)
                    Text(lab.prompts[lab.language]).fixedSize(horizontal:false,vertical:true)
                    Button("Record 5 seconds",systemImage:"mic"){lab.record()}
                    Button("Import phrase · 5 seconds",systemImage:"folder"){target=false;picking=true}
                    if lab.source != nil {Text(lab.diagnostics).font(.caption)}
                    Text("Identity shapes the converted voice using your speech and restores attacks. Clarity shapes your original voice using the conversion. Both can reveal your natural voice.").font(.caption)
                    Button("Compare three reference windows"){lab.prepare(false,windows:true)}.disabled(lab.source == nil || lab.reference == nil)
                    Button("Compare baseline and both hybrids"){lab.prepare(false)}.disabled(lab.source == nil || lab.reference == nil)
                }.disabled(lab.busy)
                if !lab.live && !lab.clips.isEmpty {comparisons}
                Section("3   Live · headphones required") {
                    if lab.lowPower {Text("Turn off Low Power Mode for consistent timing.").foregroundStyle(.orange)}
                    Text("Experimental · 100 ms blocks. Test the recorded phrase first.").font(.caption)
                    Picker("Live input",selection:$lab.variant) {
                        Text("Baseline").tag(0)
                        Text("Identity").tag(1)
                        Text("Clarity").tag(2)
                    }.pickerStyle(.segmented)
                    if lab.variant>0 {Text("Hybrid modes can reveal your original voice.").font(.caption)}
                    Toggle("Shorter playback buffer",isOn:$lab.shorter)
                    Text("45 ms instead of 100 ms. Turn off if you hear gaps.").font(.caption)
                    Toggle("Prefer iPhone microphone",isOn:$lab.phoneMic)
                    Button("Prepare live voice",systemImage:"headphones"){lab.prepare(true)}.disabled(lab.reference == nil)
                    Text("Start at low volume. Speak after starting the microphone. Stop to compare the first five seconds. Delay is an estimate including queued audio.").font(.footnote)
                }.disabled(lab.busy)
                Section {
                    Button("Stop and clear audio",role:.destructive){lab.clear()}
                } footer: {
                    Text("On device · 16 kHz. Backgrounding clears recordings. TVTSyn by Quamer et al. · CC BY-NC 4.0 · SpeechBrain. For noncommercial tests with permission.")
                }
            }.navigationTitle("VoiceShift Hybrid V1")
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
