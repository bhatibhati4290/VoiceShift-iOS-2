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


import Accelerate
import ZIPFoundation

@main struct VoiceShiftApp: App {
    var body: some Scene { WindowGroup { HybridLab().preferredColorScheme(.dark) } }
}

struct Trial {
    let report: String
    let clips: [Data]

    static func run(_ url: URL) throws -> Trial {
        let archive = try Archive(url: url, accessMode: .read)
        func read(_ name: String, _ limit: Int) throws -> Data {
            guard let e = archive[name], e.type == .file,
                  e.uncompressedSize <= UInt64(limit) else { throw Problem("Missing or oversized " + name) }
            var data = Data()
            _ = try archive.extract(e) { block in
                guard data.count + block.count <= limit else { throw Problem("Invalid file size") }
                data.append(block)
            }
            return data
        }
        func floats(_ name: String, _ count: Int) throws -> [Float] {
            let data = try read(name, count*4)
            guard data.count == count*4 else { throw Problem("Wrong dimensions in " + name) }
            var x = [Float](repeating:0,count:count)
            _ = x.withUnsafeMutableBytes { data.copyBytes(to:$0) }
            guard x.allSatisfy({$0.isFinite}) else { throw Problem("Invalid values in " + name) }
            return x
        }
        let n = 212, m = 3882
        let keys = try floats("keysT",1024*m)
        let values = try floats("values",m*256)
        let center = try floats("center",1024)
        let x = try floats("xlsr",n*2048)
        let raw = try floats("bn",n*256)
        let rms = try floats("rms",n)
        let expected = try floats("expected",n*256)
        let clips = try ["Source_4.wav","4A.wav","4C.wav"].map { try read($0,1000000) }
        var q = [Float](repeating:0,count:n*1024)
        var scores = [Float](repeating:0,count:n*m)
        var result = raw
        let start = ProcessInfo.processInfo.systemUptime
        for i in 0..<n {
            var norm: Float = 0
            for j in 0..<1024 {
                let offset = i*2048+j
                let v = (x[offset]+x[offset+1024])*0.5-center[j]
                q[i*1024+j] = v
                norm += v*v
            }
            let scale: Float = 1/max(norm.squareRoot(),1e-12)
            for j in 0..<1024 { q[i*1024+j] *= scale }
        }
        vDSP_mmul(q,1,keys,1,&scores,1,vDSP_Length(n),vDSP_Length(m),1024)
        var active = 0
        for i in 0..<n where rms[i] > 0.003 {
            active += 1
            var top = [Int](repeating:0,count:8)
            var best = [Float](repeating:-Float.infinity,count:8)
            for k in 0..<m {
                let v = scores[i*m+k]
                if v <= best[7] { continue }
                var a = 7
                while a > 0 && v > best[a-1] {
                    top[a] = top[a-1]; best[a] = best[a-1]; a -= 1
                }
                top[a] = k; best[a] = v
            }
            let w = best.map { expf(($0-best[0])/0.05) }
            let total = w.reduce(0,+)
            for j in 0..<256 {
                var sum: Float = 0
                for k in 0..<8 { sum += w[k]*values[top[k]*256+j] }
                let t = i*256+j
                result[t] = raw[t]*0.7 + 0.3*sum/total
            }
        }
        let ms = (ProcessInfo.processInfo.systemUptime-start)*1000
        var err = 0.0, energy = 0.0, delta = 0.0
        for i in result.indices {
            let d = Double(result[i]-expected[i])
            let v = Double(expected[i]-raw[i])
            err += d*d; energy += v*v
            delta = max(delta,abs(d))
        }
        guard energy > 0, err.isFinite else { throw Problem("Invalid reference blend") }
        let ratio = sqrt(err/energy)
        let status = ratio < 0.001 ? "Match" : "Review mismatch"
        let info = String(format:"%.1f ms for 212 frames\n%d active frames\nRelative blend error %.5g\nMax absolute error %.5g",ms,active,ratio,delta)
        return Trial(report:status+"\n"+info,clips:clips)
    }
}

struct HybridLab: View {
    @State private var picking = false
    @State private var busy = false
    @State private var trial: Trial?
    @State private var player: AVAudioPlayer?
    @State private var error = ""
    var body: some View {
        NavigationStack {
            List {
                Section {
                    Text("Hybrid V2 · 4C").font(.title.bold())
                    Text("Hindi retrieval · 30% blend").foregroundStyle(.mint)
                    Text("Test the iPhone blend against Kaggle using the random conversation clip.")
                }
                Section {
                    Button(busy ? "Checking…" : "Import Hybrid4C.zip") { picking = true }.disabled(busy)
                    if !error.isEmpty { Text(error).foregroundStyle(.orange) }
                    if let trial { Text(trial.report).monospacedDigit().textSelection(.enabled) }
                } header: { Text("On-device test") }
                footer: { Text("Timing covers retrieval and blending only. The speech encoders and generator ran on Kaggle.") }
                if let trial {
                    Section("Kaggle recordings") {
                        ForEach(0..<3,id:\.self) { i in
                            Button(["Original","4A · Baseline","4C · Hybrid"][i]) {
                                do {
                                    player?.stop()
                                    let session = AVAudioSession.sharedInstance()
                                    try session.setCategory(.playback)
                                    try session.setActive(true)
                                    player = try AVAudioPlayer(data:trial.clips[i])
                                    if player?.play() != true { error = "Playback unavailable" }
                                } catch let e { error = e.localizedDescription }
                            }
                        }
                        Button("Stop") { player?.stop() }
                    }
                }
            }.navigationTitle("VoiceShift")
            .sheet(isPresented:$picking) {
                LocalPicker(kind:.engine) { url in
                    picking = false
                    guard let url else { return }
                    busy = true; error = ""; trial = nil; player?.stop()
                    Task { @MainActor in
                        defer { busy = false }
                        do { trial = try await Task.detached { try Trial.run(url) }.value }
                        catch let e { error = e.localizedDescription }
                    }
                }
            }
        }
    }
}
