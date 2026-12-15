import Foundation
import AVFoundation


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

    static func fromFile(_ url: URL) throws -> [Float] {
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
        return try select(values)
    }

    static func select(_ values: [Float]) throws -> [Float] {
        guard values.count >= size else { throw ProfileFailure.tooShort }
        var best = [Float]()
        var score = 0
        for start in stride(from: 0, through: values.count - size, by: size / 2) {
            let chunk = Array(values[start..<(start+size)])
            guard chunk.allSatisfy({ $0.isFinite }), chunk.lazy.filter({ abs($0) > 0.995 }).prefix(50).count < 50 else { continue }
            let peak = chunk.reduce(Float.zero) { max($0,abs($1)) }
            let threshold = max(0.002,peak*0.025)
            let occupied = stride(from: 0, to: size, by: 441).filter { i in
                chunk[i..<(i+441)].reduce(Float.zero) { $0+$1*$1 } > threshold * threshold * 441
            }.count
            if occupied > score {
                score = occupied
                let gain = min(6,0.75/max(0.001,peak))
                best = chunk.map { $0*gain }
            }
        }
        guard score >= 75 else { throw ProfileFailure.weak }
        return best
    }
}
