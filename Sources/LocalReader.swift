import SwiftUI
import AVFoundation

enum LanguageMode: String, CaseIterable {
    case hindi = "Hindi"
    case mixed = "Hinglish"
    case english = "English"
    var example: String {
        switch self {
        case .hindi: return "नमस्ते, आज आप कैसे हैं?"
        case .mixed: return "आज शाम को हमारी meeting है और कल office जाना है।"
        case .english: return "Hey, how was your day? I just got home."
        }
    }
}

// Serializes the native engines off the main actor. No Apple speech service or voice lookup.
private actor SpeechWorker {
    static let shared = SpeechWorker()
    func decode(_ audio: [Float], mode: LanguageMode) -> String {
        guard !Task.isCancelled else { return "" }
        return autoreleasepool {
            // Allow six tokens per second even when Devanagari needs many byte fragments.
            let signal = mode == .english ? audio :
                [Float](repeating: 0, count: 8820) + audio + [Float](repeating: 0, count: 264600)
            return signal.withUnsafeBufferPointer { ptr in
                guard let first = ptr.baseAddress else { return "" }
                let words = VSDecode(first, Int32(ptr.count), mode != .english) ?? ""
                var bytes = [UInt8]()
                let digits = Array(words.utf8)
                for i in stride(from: 0, to: digits.count - 1, by: 2) {
                    guard let b = UInt8(String(decoding: digits[i...i+1], as: UTF8.self), radix: 16) else { return "" }
                    bytes.append(b)
                }
                return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines.union(CharacterSet(charactersIn: "�")))
            }
        }
    }
    func generate(_ words: String, mode: LanguageMode) -> [Float]? {
        guard !Task.isCancelled else { return nil }
        return autoreleasepool {
            guard let data = VSSynthesize(words, mode != .english), !data.isEmpty else { return nil }
            var samples = [Float](repeating: 0, count: data.count / 4)
            _ = samples.withUnsafeMutableBytes { data.copyBytes(to: $0) }
            guard samples.allSatisfy({ $0.isFinite }) else { return nil }
            let peak = samples.reduce(Float(0)) { max($0, abs($1)) }
            guard peak > 0.0001 else { return nil }
            let gain = min(1.3, 0.82 / peak)
            return samples.map { $0 * gain }
        }
    }
}

@MainActor final class LocalReader: ObservableObject {
    @Published var text = ""
    @Published var mode: LanguageMode = .mixed
    func clear() { text = "" }
    func recognize(_ samples: [Float]) async -> String {
        await SpeechWorker.shared.decode(samples, mode: mode)
    }
    func synthesize(_ words: String) async -> [Float]? {
        await SpeechWorker.shared.generate(words, mode: mode)
    }
}

struct ReaderSettings: View {
    @ObservedObject var reader: LocalReader
    var busy: Bool
    var play: (String) -> Void
    var body: some View {
        Section("Offline Revoice") {
            Picker("Spoken language", selection: $reader.mode) {
                ForEach(LanguageMode.allCases, id: \.self) { mode in Text(mode.rawValue).tag(mode) }
            }.pickerStyle(.segmented)
            .onChange(of: reader.mode) { _, _ in reader.clear() }
            Button("Listen to example") { play(reader.mode.example) }
            TextField("Record or enter words", text: $reader.text, axis: .vertical)
                .autocorrectionDisabled()
            Button("Play revoiced words") { play(reader.text) }
                .disabled(reader.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            if reader.mode == .mixed {
                Text("Hindi-led recognition. Use देवनागरी for Hindi and Latin letters for English. Check names and mixed words before playback.").font(.footnote)
            }
            Text("Models run on this phone. The first recording can take longer to process.").font(.footnote)
        }.disabled(busy)
    }
}
