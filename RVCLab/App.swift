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

@MainActor private final class Lab: ObservableObject {
    @Published var reference:[Float]?
    @Published var source:[Float]?
    @Published var clips=[[Float]]()
    @Published var labels=[String]()
    @Published var busy=false
    @Published var status="Ready"
    @Published var diagnostics=""
    @Published var referenceName=""
    @Published var timing=""
    private var engine=AVAudioEngine()
    private let session=AVAudioSession.sharedInstance()
    private var task:Task<Void,Never>?
    private var tapped=false
    private var player:AVAudioPlayerNode?
    private var generation=UUID()
    private var route=""
    private let duration=5
    func load(_ url:URL, target:Bool,append:Bool) {
        do {
            let values=try VoiceProfile.fromFile(url,phrase:!target)
            if target {
                if append,let old=reference {
                    guard old.count+values.count<=1440000 else {status="Combined reference exceeds 90 seconds.";return}
                    reference=old+values;referenceName+=" + "+url.lastPathComponent
                } else {reference=values;referenceName=url.lastPathComponent}
            }
            else {source=values;diagnostics=url.lastPathComponent}
            timing="";clips=[];labels=[];status="Ready"
        }catch{status=error.localizedDescription}
    }
    func compare(_ modes:[Bool]) {
        guard !busy,let ref=reference,let x=source else{return}
        busy=true;clips=[CompareVC.level(x)];labels=["Source"];timing=""
        let path=Bundle.main.bundleURL
        task=Task {
            defer{busy=false}
            do {
                for small in modes {
                    let title=small ? "Compact":"Full"
                    status="Converting · "+title
                    let t=ProcessInfo.processInfo.systemUptime
                    let pair=try await Task.detached(priority:.userInitiated){
                        try CompareVC.process(path,ref,x,small)
                    }.value
                    timing+=String(format:"%@ %.2f s  ",title,ProcessInfo.processInfo.systemUptime-t)
                    clips+=pair;labels+=[title+" · V2",title+" · Context",title+" · Adaptive",title+" · Rebuild"]
                }
                status="Comparison ready"
            }catch{status=error.localizedDescription}
        }
    }
    func stop(){
        generation=UUID();closeAudio();busy=false;status="Ready"
    }
    var playing:Bool {player != nil}
    private func closeAudio() {
        player?.stop()
        player = nil
        if tapped { engine.inputNode.removeTap(onBus: 0); tapped = false }
        engine.stop()
        engine = AVAudioEngine()
        try? session.setActive(false, options: .notifyOthersOnDeactivation)
    }



    func record() {
        guard !busy else { return }
        generation = UUID()
        timing=""
        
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
        startPlayback(Array(samples.prefix(1440000)))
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


struct ContentView:View {
    @StateObject private var lab=Lab()
    @State private var target=false
    @State private var adding=false
    @State private var picking=false
    @State private var exporting=false
    @State private var doc:MonitorWAV?
    @State private var filename="Hybrid"
    var body:some View {
        NavigationStack {
            VStack(alignment:.leading) {
                HStack {
                    if lab.busy {ProgressView()}
                    Text(lab.status).font(.headline)
                    Spacer()
                    if lab.playing {Button("Stop"){lab.stop()}}
                }.padding(.horizontal)
                Form {
                    Section("1   Target voice") {
                        Button("Import reference"){target=true;adding=false;picking=true}
                        if let ref=lab.reference {
                            Text(lab.referenceName+" · "+String(format:"%.1f s",Double(ref.count)/16000)).font(.caption)
                            Button("Add same speaker sample"){target=true;adding=true;picking=true}
                            Text("10–30 s per file · up to 90 s total. Use different phrases from the same consenting speaker.").font(.caption)
                            Button("Play reference"){lab.listen(ref,"Reference")}
                        } else {Text("Choose 10–30 seconds of clear speech from one consenting speaker.").font(.caption)}
                    }
                    Section("2   Same five seconds") {
                        Button("Import phrase"){target=false;adding=false;picking=true}
                        Button("Record 5 seconds"){lab.record()}
                        if let x=lab.source {
                            Text(lab.diagnostics).font(.caption)
                            Button("Play original"){lab.listen(x,"Original")}
                        }
                    }
                    Section("3   Offline comparison") {
                        Group {
                            Button("Compare · Full"){lab.compare([false])}.font(.headline)
                            Button("Compare · Compact"){lab.compare([true])}
                        }.disabled(lab.source==nil || lab.reference==nil)
                        if !lab.timing.isEmpty {Text(lab.timing).font(.caption.monospacedDigit())}
                        Text("V2 uses four matches. Context compares nearby sounds with eight matches. Adaptive restores more of your voice on weak matches and sharp consonants. Rebuild keeps your voice as a control.").font(.caption)
                    }
                    if !lab.clips.isEmpty {
                        Section("Listen and export") {
                            ForEach(lab.clips.indices,id: \.self){i in
                                HStack {
                                    Button(lab.labels[i],systemImage:"play.fill"){lab.listen(lab.clips[i],lab.labels[i])}
                                    Spacer()
                                    Button("WAV"){filename=lab.labels[i];doc=MonitorWAV(lab.clips[i]);exporting=true}
                                }.buttonStyle(.borderless)
                            }
                        }
                    }
                    Text("On-device kNN-VC · WavLM + HiFi-GAN. Audio may retain your original voice.").font(.caption)
                }.disabled(lab.busy)
            }.navigationTitle("VoiceShift Hybrid V3").navigationBarTitleDisplayMode(.inline)
        }
        .sheet(isPresented:$picking){ReferencePicker{url in
            picking=false
            if let url {lab.load(url,target:target,append:adding)}
        }}
        .fileExporter(isPresented:$exporting,document:doc,contentType:.wav,defaultFilename:filename){result in
            if case .failure(let e)=result {lab.status=e.localizedDescription}
        }
    }
}