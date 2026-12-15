import Foundation
import AVFoundation
import CoreML

enum ProfileFailure: LocalizedError {
    case tooShort, weak, invalid, missing
    var errorDescription: String? {
        switch self {
        case .tooShort: return "Use at least 10 seconds of one person speaking."
        case .weak: return "Too little clear speech. Try 15–30 seconds without long pauses, loud noise or clipping."
        case .invalid: return "Could not read this sample. Try a WAV or M4A file."
        case .missing: return "Voice profile encoder missing from this build."
        }
    }
}

enum VoiceProfile {
    static let rate = 22050
    static let size = 5 * rate
    static let padded = 431 * 256

    static func fromFile(_ url: URL) throws -> Data {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let input = file.processingFormat
        let hz = input.sampleRate
        guard hz >= 8000, hz <= 192000, input.channelCount > 0, input.channelCount <= 8 else { throw ProfileFailure.invalid }
        guard Double(file.length) >= hz * 10 else { throw ProfileFailure.tooShort }
        // Read exactly the available frames. Some decoders report a read past EOF as an error.
        guard let mono = AVAudioFormat(standardFormatWithSampleRate: hz, channels: 1),
              let source = AVAudioPCMBuffer(pcmFormat: input, frameCapacity: 8192),
              let mixed = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: UInt32(min(file.length,Int64(30*hz)))),
              let target = mixed.floatChannelData?[0] else { throw ProfileFailure.invalid }
        var used = 0
        while used < Int(mixed.frameCapacity) {
            let count = min(Int(source.frameCapacity), Int(mixed.frameCapacity)-used)
            try file.read(into: source, frameCount: UInt32(count))
            let n = Int(source.frameLength)
            if n == 0 { break }
            guard let channels = source.floatChannelData else { throw ProfileFailure.invalid }
            for i in 0..<n {
                var sum: Float = 0
                for c in 0..<Int(input.channelCount) { sum += channels[c][i] }
                target[used+i] = sum / Float(input.channelCount)
            }
            used += n
        }
        mixed.frameLength = UInt32(used)
        guard used > 0 else { throw ProfileFailure.invalid }
        var values: [Float]
        if hz == Double(rate) {
            values = Array(UnsafeBufferPointer(start:target, count:used))
        } else {
            guard let output = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1),
                  let converter = AVAudioConverter(from: mono, to: output),
                  let dest = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: UInt32(30 * rate + 1024))
            else { throw ProfileFailure.invalid }
            var sent = false
            var err: NSError?
            let status = converter.convert(to: dest, error: &err) { _, flag in
                if sent { flag.pointee = .endOfStream; return nil }
                sent = true
                flag.pointee = .haveData
                return mixed
            }
            if let err { throw err }
            guard status != .error, let data = dest.floatChannelData?[0] else { throw ProfileFailure.invalid }
            values = Array(UnsafeBufferPointer(start:data, count:min(Int(dest.frameLength),30*rate)))
        }
        // Account for fractional resampler delay only after checking source duration.
        if values.count >= 2 * size - 512 && values.count < 2 * size {
            values += Array(repeating: 0, count: 2 * size - values.count)
        }
        return try extract(values)
    }

    // Downweight isolated windows without selecting a single phrase as the speaker.
    static func consensus(_ vectors: [[Float]]) -> [Float] {
        let center = vectors[0].indices.map { i in vectors.map { $0[i] }.sorted()[vectors.count / 2] }
        let distances = vectors.map { v -> Float in
            var squared: Float = 0
            for i in center.indices {
                let delta = center[i] - v[i]
                squared += delta * delta
            }
            return sqrt(squared)
        }
        let radius = max(Float(0.0001), distances.sorted()[vectors.count / 2])
        var total = [Float](repeating: 0, count: center.count)
        var weight: Float = 0
        for (v,d) in zip(vectors, distances) {
            let w = min(1, radius / max(d, 0.0001))
            for i in total.indices { total[i] += v[i] * w * w }
            weight += w * w
        }
        return total.map { $0 / weight }
    }

    static func extract(_ audio: [Float]) throws -> Data {
        guard audio.count >= 2 * size else { throw ProfileFailure.tooShort }
        guard let url = Bundle.main.url(forResource: "Profile", withExtension: "mlmodelc") else { throw ProfileFailure.missing }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: url, configuration: config)
        var vectors = [[Float]]()
        let end = min(audio.count, 6 * size)
        var activity = [Int]()
        var acceptedStarts = [Int]()
        for start in stride(from: 0, through: end-size, by: size) {
            try Task.checkCancellation()
            let raw = audio[start..<(start+size)]
            let part = raw
            guard part.allSatisfy({ $0.isFinite }),
                  raw.lazy.filter({ abs($0) >= 0.995 }).prefix(110).count < 110 else { continue }
            let peak = part.reduce(Float.zero) { max($0, abs($1)) }
            let threshold = max(Float(0.001), peak * 0.018)
            let rms: [Float] = stride(from: part.startIndex, to: part.endIndex, by: 441).map { start in
                let energy = part[start..<(start + 441)].reduce(Float.zero) { $0 + $1 * $1 }
                return sqrt(energy / 441)
            }.sorted()
            let active = rms.filter { $0 > threshold }.count
            guard active >= 60 else { continue }
            // Match the loudness target used for the source utterance.
            let gain = min(8, 0.055 / rms[225], 0.85 / peak)
            let vector: [Float] = try autoreleasepool {
                let array = try MLMultiArray(shape: [1,1,NSNumber(value:padded)], dataType: .float32)
                let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
                for (i,v) in part.enumerated() { ptr[i] = v * gain }
                for i in size..<padded { ptr[i] = 0 }
                let features = try MLDictionaryFeatureProvider(dictionary: ["audio": MLFeatureValue(multiArray:array)])
                let out = try model.prediction(from: features)
                guard let embedding = out.featureValue(for: "embedding")?.multiArrayValue, embedding.count == 256 else { throw ProfileFailure.invalid }
                return (0..<256).map { embedding[$0].floatValue }
            }
            if vector.allSatisfy({ $0.isFinite }) { vectors.append(vector); acceptedStarts.append(start); activity.append(active) }
        }
        guard vectors.count >= 2, acceptedStarts.last! - acceptedStarts.first! >= size else { throw ProfileFailure.weak }
        let ranked = vectors.indices.sorted { activity[$0] > activity[$1] }
        let mean = consensus(ranked.prefix(3).map { vectors[$0] })
        guard mean.allSatisfy({ $0.isFinite }), mean.contains(where: { abs($0) > 0.00001 }) else { throw ProfileFailure.invalid }
        return mean.withUnsafeBytes { Data($0) }
    }
}

struct NamedVoice: Codable, Identifiable {
    let id: UUID
    let name: String
    let data: Data
    static func read(_ data: Data) throws -> [NamedVoice] {
        let voices: [NamedVoice]
        if let decoded = try? JSONDecoder().decode([NamedVoice].self, from: data) {
            voices = decoded
        } else {
            voices = [NamedVoice(id: UUID(), name: "Previous voice", data: data)]
        }
        for voice in voices {
            guard voice.data.count == 1024, voice.data.withUnsafeBytes({ bytes in
                (0..<256).allSatisfy { bytes.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self).isFinite }
            }) else { throw ProfileFailure.invalid }
        }
        return voices
    }
}
