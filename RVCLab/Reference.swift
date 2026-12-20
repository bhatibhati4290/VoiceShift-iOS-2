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
    static let rate = 16000
    static let size = 5 * rate
    static let padded = 431 * 256

    static func fromFile(_ url: URL, phrase: Bool = false, seconds: Int = 5) throws -> [Float] {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let input = file.processingFormat
        let hz = input.sampleRate
        guard hz >= 8000, hz <= 192000, input.channelCount > 0, input.channelCount <= 8 else { throw ProfileFailure.invalid }
        guard phrase || Double(file.length) >= hz * 10 else { throw ProfileFailure.tooShort }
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
        if phrase {
            let n = seconds == 15 && values.count > size + 512 ? 3*size : size
            var first = Array(values.prefix(n))
            first += Array(repeating: 0, count: n - first.count)
            return try phraseSamples(first)
        }
        // Account for fractional resampler delay only after checking source duration.
        if values.count >= 2 * size - 512 && values.count < 2 * size {
            values += Array(repeating: 0, count: 2 * size - values.count)
        }
        return try referenceBlocks(values)
    }

    static func referenceBlocks(_ samples: [Float]) throws -> [Float] {
        let first = try select(samples)
        // Prefer contiguous speech. Reject clipping before normalization.
        var best = first
        var high = -Float.infinity
        for n in [128000, size] {
            guard samples.count >= n else { continue }
            for start in stride(from:0, through:samples.count-n, by:4000) {
                let x = Array(samples[start..<(start+n)])
                guard x.allSatisfy({$0.isFinite}), x.lazy.filter({abs($0)>0.995}).prefix(10).count < 10 else { continue }
                let rms = Levels.blocks(x)
                let sorted = rms.sorted()
                let loud = sorted[sorted.count*9/10]
                guard loud > 0.003 else { continue }
                let floor = sorted[sorted.count/10]
                let threshold = max(0.002, loud*0.10, floor*1.6)
                let active = rms.filter { $0 > threshold }.count
                let fraction = Float(active)/Float(rms.count)
                guard fraction >= 0.4 else { continue }
                let score = fraction - 0.45*floor/loud - 0.1*(rms.first!+rms.last!)/loud
                if score > high {
                    high = score
                    let peak = x.reduce(Float.zero){max($0,abs($1))}
                    best = x.map { $0*min(6,0.75/peak) }
                }
            }
            if high.isFinite { break }
        }
        return best
    }

    static func phraseSamples(_ samples: [Float]) throws -> [Float] {
        if samples.count == size { return try select(samples) }
        guard samples.count == 3*size, samples.allSatisfy({ $0.isFinite }) else { throw ProfileFailure.invalid }
        _ = try select(samples)
        let peak = samples.reduce(Float.zero) { max($0,abs($1)) }
        let gain = min(6,0.75/max(0.001,peak))
        return samples.map { $0*gain }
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
            let occupied = stride(from: 0, to: size, by: 320).filter { i in
                chunk[i..<(i+320)].reduce(Float.zero) { $0+$1*$1 } > threshold * threshold * 320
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

enum Levels {
    static func blocks(_ x: [Float]) -> [Float] {
        stride(from: 0, to: x.count, by: 320).map { i in
            let end = min(x.count,i+320)
            let e = x[i..<end].reduce(Float.zero) { $0 + $1*$1 }
            return sqrt(e / Float(end-i))
        }
    }
    static func lift(_ x: [Float]) -> [Float] {
        let rms = blocks(x)
        let typical = rms.sorted()[rms.count*9/10]
        var gain = [Float]()
        for i in rms.indices {
            let peak = rms[max(0,i-3)...min(i+3,rms.count-1)].max() ?? 0
            let factor = min(2,sqrt(typical / max(peak,0.0001)))
            gain.append(peak < typical*0.04 ? 1 : max(1,factor))
        }
        var smooth: Float = 1
        var y = x
        for i in x.indices {
            smooth += (gain[i/320]-smooth)*0.001
            y[i] *= smooth
        }
        let trim = min(1,0.90 / max(0.001,y.reduce(Float.zero) { max($0,abs($1)) }))
        return y.map { $0*trim }
    }
    static func check(_ x: [Float], _ y: [Float]) -> String {
        let a = blocks(x), b = blocks(y)
        let high = a.sorted()[a.count*9/10]
        let low = b.sorted()[b.count*9/10]
        var run = 0
        for i in 0..<min(a.count,b.count) {
            let near = b[max(0,i-2)...min(b.count-1,i+2)].max() ?? 0
            run = a[i] > high*0.10 && near < low*0.04 ? run+1 : 0
            if run >= 4 { return String(format: "Possible output dip near %.2f s", Double(i-3)*0.02) }
        }
        return "No sustained output dip detected"
    }
}

