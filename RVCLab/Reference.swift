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

enum Finish: String, CaseIterable {
    case original = "Original", natural = "Natural", studio = "Studio", hd = "HD"

    // Peaking biquad at 16 kHz, Q = 0.85.
    static func bell(_ x:[Float], _ hz:Double, _ db:Double) -> [Float] {
        let w = Double.pi*hz/8000
        let a = pow(10.0,db/40)
        let alpha = sin(w)/1.7
        let norm = 1/(1+alpha/a)
        let b0 = (1+alpha*a)*norm, b1 = -2*cos(w)*norm
        let b2 = (1-alpha*a)*norm, a2 = (1-alpha/a)*norm
        var u = 0.0, v = 0.0
        return x.map { sample in
            let s = Double(sample), y = b0*s+u
            u = b1*(s-y)+v
            v = b2*s-a2*y
            return Float(y)
        }
    }

    // Reference-trained nearest-neighbour regression of treble energy.
    // Match on level and low/mid spectral balance, never copy voice samples.
    struct Frame {
        let level: Float, bass: Float, mid: Float, air: Float
        func distance(_ b:Frame) -> Float {
            abs(level-b.level)*0.35 + abs(bass-b.bass) + abs(mid-b.mid)
        }
    }
    static func frames(_ x:[Float]) -> [Frame] {
        let rms = Levels.blocks(x)
        let norm = max(0.00001,rms.sorted()[rms.count*9/10])
        func band(_ hz:Double) -> [Float] {
            let y = bell(x,hz,6)
            return Levels.blocks(zip(y,x).map { $0.0-$0.1 })
        }
        let low = band(300), mid = band(1450), top = band(4800)
        return rms.indices.map { i in
            let r = max(0.00001,rms[i])
            return Frame(level:r/norm,bass:low[i]/r,mid:mid[i]/r,air:top[i]/r)
        }
    }
    func render(_ x:[Float], reference:[Float]) -> [Float] {
        guard self != .original, !x.isEmpty else { return x }
        let strong = self == .studio
        var y = Self.bell(x,340,strong ? -2.6 : -1.35)
        y = Self.bell(y,3150,strong ? 3.0 : 1.45)
        if strong { y = Self.bell(y,5600,1.1) }
        if self == .hd && !reference.isEmpty {
            let bank = Self.frames(reference).filter { $0.level > 0.08 }
            let air = Self.bell(y,4800,6)
            let gains = Self.frames(y).map { f -> Float in
                guard f.level > 0.08, bank.count >= 12 else { return 0 }
                let nearest = bank.sorted { f.distance($0) < f.distance($1) }.prefix(12)
                let target = nearest.reduce(Float.zero){$0+$1.air}/12
                return min(0.38,max(-0.18,(target-f.air)/max(0.12,f.air)*0.5))
            }
            var g:Float = 0
            for i in y.indices {
                g += (gains[i/320]-g)*0.003
                y[i] += g*(air[i]-y[i])
            }
        }
        let balanced = Levels.lift(y)
        let mix:Float = strong ? 0.48 : 0.22
        for i in y.indices { y[i] += mix*(balanced[i]-y[i]) }
        let e = x.reduce(Float.zero){$0+$1*$1}
        let out = y.reduce(Float.zero){$0+$1*$1}
        let peak = y.reduce(Float.zero){max($0,abs($1))}
        let gain = min(sqrt(e/max(out,1e-12)),0.94/max(peak,1e-6))
        return y.map{$0*gain}
    }
}

// Consume each microphone sample once. Overlapping windows reuse identical levels.
struct MonitorDSP {
    private var prev:Float = 0, hp:Float = 0, peak:Float = 0.15
    private var power:Float = 0, floorLevel:Float = 0.00045, gate:Float = 0
    private var hold = 0
    private var tail = [Float]()
    private var processed = [Float](repeating:0,count:38400)
    private var levels = [Float](repeating:0,count:38400)
    static func limit(_ x:Float) -> Float {
        let a = abs(x)
        if a <= 0.70 { return x }
        let z = (a-0.70)/0.25
        return (x < 0 ? -1 : 1)*(0.70+0.25*z/(1+z))
    }
    mutating func push(_ pcm:[Float]) -> [Float] {
        processed.removeFirst(pcm.count)
        levels.removeFirst(pcm.count)
        for s in pcm {
            hp = s-prev+0.975*hp
            prev = s
            power += 0.006*(hp*hp-power)
            let rms = sqrt(max(0,power))
            floorLevel += (rms < floorLevel ? Float(0.0005) : 0.000006)*(rms-floorLevel)
            let threshold = min(Float(0.004),max(0.0006,2.6*floorLevel))
            if rms > threshold { hold = 2880 }
            let target:Float = hold > 0 ? 1 : min(1,rms/threshold)*0.06
            hold = max(0,hold-1)
            gate += (target-gate)*(target > gate ? 0.022 : 0.001)
            peak = max(abs(hp),peak*0.99996)
            processed.append(Self.limit(hp*min(12,0.68/max(peak,0.01)))*gate)
            levels.append(gate)
        }
        return processed
    }
    mutating func join(_ wave:[Float],step:Int,reference:[Float]) -> ([Float],[Float]) {
        let overlap = 640
        let start = 34560-step-overlap
        var joined = Array(wave[start..<34560])
        for j in 0..<overlap {
            let mix = 0.5-0.5*cos(Float.pi*Float(j)/Float(overlap))
            joined[j] = mix*joined[j]+(1-mix)*(tail.isEmpty ? 0 : tail[j])
        }
        tail = Array(joined.suffix(overlap))
        joined.removeLast(overlap)
        var hd = Finish.hd.render(joined,reference:reference)
        for j in hd.indices { hd[j] = Self.limit(hd[j]*levels[start+j]) }
        return (joined.map(Self.limit),hd)
    }
}
