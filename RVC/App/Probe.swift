import SwiftUI
import UniformTypeIdentifiers
import AVFoundation
import UIKit

private enum ImportKind: String, Identifiable {
    case engine, phrase
    var id: String { rawValue }
    var types: [UTType] {
        if self == .engine { return [.zip, .archive, .data] }
        return [.audio, .mpeg4Movie, .quickTimeMovie, .data]
    }
}

// Request an app-local copy from Files, including external and cloud providers.
// The delegate captures the selection kind for this presentation only.
private struct LocalPicker: UIViewControllerRepresentable {
    let kind: ImportKind
    let finish: (URL?) -> Void

    func makeCoordinator() -> Delegate { Delegate(finish) }
    func makeUIViewController(context: Context) -> UIDocumentPickerViewController {
        let picker = UIDocumentPickerViewController(forOpeningContentTypes: kind.types, asCopy: true)
        picker.allowsMultipleSelection = false
        picker.delegate = context.coordinator
        return picker
    }
    func updateUIViewController(_ picker: UIDocumentPickerViewController, context: Context) {}

    final class Delegate: NSObject, UIDocumentPickerDelegate {
        private var callback: ((URL?) -> Void)?
        init(_ callback: @escaping (URL?) -> Void) { self.callback = callback }
        private func resolve(_ url: URL?) {
            let handler = callback
            callback = nil
            handler?(url)
        }
        func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
            resolve(urls.first)
        }
        func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) { resolve(nil) }
    }
}

@main struct VoiceShiftApp: App {
    var body: some Scene { WindowGroup { Studio().preferredColorScheme(.dark) } }
}

struct Studio: View {
    @State private var picker: ImportKind?
    @State private var importError: String?
    @State private var phraseName = ""
    @State private var installed = Pack.current != nil
    @State private var busy = false
    @State private var recording = false
    @State private var recorder: AVAudioRecorder?
    @State private var player: AVAudioPlayer?
    @State private var source: URL?
    @State private var output: URL?
    @State private var raw = [Float]()
    @State private var shift = 7
    @State private var strong = true
    @State private var message = ""
    @State private var stats = ""
    @State private var autoStop: Task<Void,Never>?

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Label(installed ? "Hindi V2 · Installed" : "Choose your engine ZIP",systemImage:installed ? "checkmark.seal.fill" : "shippingbox")
                    Button(installed ? "Replace engine" : "Import engine from Files") {
                        player?.stop()
                        picker = .engine
                    }.disabled(recording)
                } header: { Text("01   Private voice") }
                footer: { Text("Use your own Step 17 ZIP. Audio stays on this iPhone.") }
                Section("02   Phrase · up to 15 seconds") {
                    Button {
                        if recording { stopRecording() } else { beginRecording() }
                    } label: {
                        Label(recording ? "Stop recording" : "Record a phrase",systemImage:recording ? "stop.circle.fill" : "mic.fill")
                    }.tint(recording ? .red : .mint)
                    Button("Import audio") { player?.stop(); picker = .phrase }.disabled(recording)
                    if let source {
                        Text(phraseName).font(.caption).lineLimit(2)
                        Button(String(format:"Play original · %.1f s",Double(raw.count)/16000)) { play(source) }.disabled(recording)
                    }
                }
                Section("03   Voice settings") {
                    Picker("Retrieval",selection:$strong) {
                        Text("Balanced · 50%").tag(false)
                        Text("Strong · 80%").tag(true)
                    }.pickerStyle(.segmented)
                    Stepper("Pitch   "+String(format:"%+d",shift)+" semitones",value:$shift,in:-12...18)
                    Button("Convert on iPhone") { convert() }
                        .buttonStyle(.borderedProminent)
                        .disabled(!installed || raw.isEmpty)
                }.disabled(recording)
                if let output {
                    Section("04   Converted · 40 kHz") {
                        Button("Play converted") { play(output) }
                        Button("Stop playback") { player?.stop() }
                        ShareLink(item:output) { Label("Save or share WAV",systemImage:"square.and.arrow.up") }
                        Text(stats).font(.footnote.monospacedDigit()).textSelection(.enabled)
                    }.disabled(recording)
                }
            }
            .navigationTitle("VoiceShift · V1.1")
            .navigationBarTitleDisplayMode(.inline)
            .safeAreaInset(edge: .top) {
                if busy || !message.isEmpty {
                    HStack {
                        if busy { ProgressView() }
                        Text(message).font(.callout).textSelection(.enabled)
                        Spacer()
                    }.padding(12).background(.thinMaterial)
                }
            }
            .disabled(busy)
            .tint(.mint)
            .onChange(of:strong) { invalidate() }
            .onChange(of:shift) { invalidate() }
            .sheet(item: $picker) { kind in
                LocalPicker(kind: kind) { url in
                    picker = nil
                    guard let url else { message = "Selection cancelled."; return }
                    load(url,engine: kind == .engine, imported: true)
                }
            }
            .alert("Import failed", isPresented: Binding(
                get: { importError != nil },
                set: { if !$0 { importError = nil } }
            )) {
                Button("OK") { importError = nil }
            } message: { Text(importError ?? "") }
        }
    }
    func invalidate() {
        player?.stop()
        output = nil
        stats = ""
    }
    func load(_ url:URL,engine:Bool, imported:Bool = false) {
        invalidate()
        busy = true
        let filename = url.lastPathComponent
        message = (engine ? "Verifying engine · " : "Reading audio · ") + filename
        Task { @MainActor in
            defer { busy = false }
            do {
                let pair = try await Task.detached(priority:.userInitiated) { () -> ([Float],URL)? in
                    // Remove only the temporary picker copy inside our own tmp folder.
                    defer {
                        let tmp = FileManager.default.temporaryDirectory.resolvingSymlinksInPath().path + "/"
                        if imported && url.resolvingSymlinksInPath().path.hasPrefix(tmp) {
                            try? FileManager.default.removeItem(at:url)
                        }
                    }
                    guard FileManager.default.isReadableFile(atPath:url.path) else {
                        throw Problem("Files could not supply a readable copy. Download the file to On My iPhone and try again.")
                    }
                    if engine && url.pathExtension.lowercased() != "zip" {
                        throw Problem("Select the compressed Step 17 engine ZIP.")
                    }
                    if !engine && url.pathExtension.lowercased() == "zip" {
                        throw Problem("Use Import engine for ZIP files. Choose a WAV or M4A for your phrase.")
                    }
                    if engine { try Pack.install(url); return nil }
                    let samples = try Sound.read(url)
                    return (samples,try Sound.write(samples,rate:16000,name:"Source"))
                }.value
                if let pair { raw = pair.0; source = pair.1; phraseName = filename; message = "Phrase ready · " + filename }
                else { installed = true; message = "Engine verified and installed." }
            } catch {
                let e = error as NSError
                let detail = filename + "\n" + e.localizedDescription + "\n" + e.domain + " (" + String(e.code) + ")"
                message = "Import failed · " + detail
                importError = detail
            }
        }
    }
    func play(_ url:URL) {
        do {
            player?.stop()
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback)
            try session.setActive(true)
            player = try AVAudioPlayer(contentsOf:url)
            player?.play()
        } catch { message = error.localizedDescription }
    }
    func beginRecording() {
        player?.stop()
        busy = true
        Task { @MainActor in
            defer { busy = false }
            do {
                guard await AVAudioApplication.requestRecordPermission() else { throw Problem("Allow microphone access in Settings.") }
                let session = AVAudioSession.sharedInstance()
                try session.setCategory(.playAndRecord,mode:.measurement,options:[.defaultToSpeaker])
                try session.setActive(true)
                let url = FileManager.default.temporaryDirectory.appendingPathComponent("phrase.wav")
                let rec = try AVAudioRecorder(url:url,settings:[AVFormatIDKey:kAudioFormatLinearPCM,AVSampleRateKey:session.sampleRate,AVNumberOfChannelsKey:1,AVLinearPCMBitDepthKey:16])
                guard rec.record(forDuration:15) else { throw Problem("Microphone unavailable") }
                recorder = rec
                recording = true
                message = "Recording · stops after 15 seconds"
                autoStop = Task { @MainActor in
                    try? await Task.sleep(nanoseconds:15000000000)
                    if !Task.isCancelled && recording { stopRecording() }
                }
            } catch { message = error.localizedDescription }
        }
    }
    func stopRecording() {
        autoStop?.cancel()
        recorder?.stop()
        recording = false
        try? AVAudioSession.sharedInstance().setActive(false)
        if let url = recorder?.url { load(url,engine:false) }
    }
    func convert() {
        guard let folder = Pack.current else { installed = false; return }
        invalidate()
        busy = true
        message = "Converting locally…"
        let samples = raw, pitch = shift, mode = strong
        Task { @MainActor in
            defer { busy = false }
            do {
                let pair = try await Task.detached(priority:.userInitiated) {
                    let (result,timing) = try Engine(folder).convert(samples,shift:pitch,mix:mode ? 0.8 : 0.5)
                    return (try Sound.write(result,rate:40000,name:"VoiceShift"),timing)
                }.value
                output = pair.0
                stats = pair.1
                message = "Conversion complete. Scroll down to listen."
            } catch { message = error.localizedDescription }
        }
    }
}
