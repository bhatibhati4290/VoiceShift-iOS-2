import Foundation


enum RVCError: LocalizedError {
    case invalid(String)
    var errorDescription: String? {
        switch self { case .invalid(let info): return info }
    }
}

final class RVCEngine {
    let directory: URL
    init(_ directory: URL) throws { self.directory = directory }
    private final class Net {
        let handle: UnsafeMutableRawPointer
        init(_ path: String) throws {
            guard let value = seed_open(path) else { throw RVCError.invalid(String(cString: seed_error())) }
            handle = value
        }
        deinit { seed_close(handle) }
    }
    private func session(_ name: String) throws -> Net {
        try Task.checkCancellation()
        return try Net(directory.appendingPathComponent(name + ".onnx").path)
    }
    private func run(_ net: Net, _ input: [Float]) throws -> [Float] {
        try Task.checkCancellation()
        var output = [Float](repeating: 0, count: 200000)
        let count = seed_run(net.handle, input, Int64(input.count), &output, 200000)
        guard count > 0 else { throw RVCError.invalid(String(cString: seed_error())) }
        output.removeLast(output.count - Int(count))
        guard output.allSatisfy({ $0.isFinite }) else { throw RVCError.invalid("Invalid model output.") }
        return output
    }

    private var encoder: Net?
    private var decoder: Net?
    private var selected = ""
    private var last = [Float]()
    private var features = [Float]()
    private var neuralPitch: Net?
    private var tracks = [Bool:[Float]]()
    func detect(_ x: [Float], neural: Bool) throws -> [Float] {
        if !neural { return Self.pitch(x) }
        if neuralPitch == nil { neuralPitch = try session("Pitch") }
        guard let neuralPitch else { throw RVCError.invalid("RMVPE unavailable. Select YIN.") }
        let f = try run(neuralPitch,x)
        guard f.count == 500, f.allSatisfy({ (0...2200).contains($0) }) else {
            throw RVCError.invalid("Invalid RMVPE pitch. Select YIN.")
        }
        return f
    }
    private(set) var report = ""
    // YIN cumulative mean normalized difference at 11025 Hz, 10 ms hop.
    static func pitch(_ x: [Float]) -> [Float] {
        let down = stride(from: 0, to: x.count-1, by: 2).map { (x[$0]+x[$0+1])*0.5 }
        var result = [Float](repeating:0,count:500)
        var d = [Float](repeating:1,count:187)
        for frame in 0..<500 {
            let base = max(0,min(down.count-512,frame*11025/100-256))
            var power: Float = 0
            for i in 0..<320 { power += down[base+i]*down[base+i] }
            if power < 0.002 { continue }
            var total: Float = 0
            for lag in 1...186 {
                var value: Float = 0
                for i in 0..<320 {
                    let delta = down[base+i]-down[base+i+lag]
                    value += delta*delta
                }
                total += value
                d[lag] = total > 0 ? value*Float(lag)/total : 1
            }
            guard var lag = (22...184).first(where: { d[$0] < 0.22 }) else { continue }
            while lag < 185 && d[lag+1] < d[lag] { lag += 1 }
            let denom = d[lag-1] + d[lag+1] - 2*d[lag]
            let refine = denom > 0 ? 0.5*(d[lag-1]-d[lag+1])/denom : 0
            result[frame] = 11025/(Float(lag)+max(-0.5,min(0.5,refine)))
        }
        let raw = result
        for i in 1..<499 { result[i] = raw[(i-1)...(i+1)].sorted()[1] }
        return result
    }

    // Preserve unvoiced consonants. Repair only isolated octave errors or brief
    // gaps bounded by similar pitches, then expand local accents in log space.
    static func accents(_ f: [Float], median: Float) -> [Float] {
        var out = f
        for i in 1..<(f.count-1) {
            let a = f[i-1], b = f[i+1]
            guard a > 0, b > 0, abs(log2(a/b)) < 0.10 else { continue }
            let center = sqrt(a*b)
            if f[i] == 0 || abs(abs(log2(f[i]/center))-1) < 0.09 { out[i] = center }
        }
        return out.map { hz in
            guard hz > 0 else { return Float.zero }
            let extra = max(Float(-0.85),min(Float(0.85),1.8*log2(hz/median)))
            return hz * pow(Float(2),extra/12)
        }
    }

    // Transfer relative loudness only. No microphone samples enter playback.
    static func dynamics(_ x: [Float], _ y: [Float]) -> [Float] {
        let hop = 441
        func envelope(_ samples: [Float]) -> [Float] {
            var sums = [Double](repeating:0,count:samples.count+1)
            for i in samples.indices { sums[i+1] = sums[i]+Double(samples[i]*samples[i]) }
            return (0...samples.count/hop).map { frame in
                let lo = max(0,frame*hop-1323), hi = min(samples.count,frame*hop+1323)
                return Float(sqrt((sums[hi]-sums[lo])/Double(hi-lo)))
            }
        }
        let src = envelope(x), dst = envelope(y)
        let a = max(0.00001,src.sorted()[src.count*4/5])
        let b = max(0.00001,dst.sorted()[dst.count*4/5])
        var gains = [Float](repeating:1,count:src.count)
        for i in src.indices {
            let s = src[i]/a, d = dst[i]/b
            guard s > 0.04, d > 0.04 else { continue }
            let ratio = (s+0.08)/(d+0.08)
            gains[i] = max(0.72,min(1.38,pow(ratio,0.48)))
        }
        let raw = gains
        for i in 1..<(raw.count-1) { gains[i] = (raw[i-1]+2*raw[i]+raw[i+1])/4 }
        var output = y
        for i in y.indices {
            let j = i/hop, t = Float(i%hop)/Float(hop)
            output[i] *= gains[j]+t*(gains[j+1]-gains[j])
        }
        return output
    }

    func convert(source: [Float], voice: String, strength: Float, semitones: Float, automatic: Bool, expressive: Bool = true, neural: Bool = true, progress: (String) -> Void) throws -> [Float] {
        guard source.count == 110250, source.allSatisfy({ $0.isFinite }), (0...1).contains(strength) else { throw RVCError.invalid("Invalid phrase") }
        let clock = ProcessInfo.processInfo
        let start = clock.systemUptime
        let cached = source == last
        if !cached {
            progress("Analyzing speech")
            if encoder == nil { encoder = try session("Content") }
            guard let encoder else { throw RVCError.invalid("Missing speech encoder") }
            let encoded = try run(encoder,source)
            guard encoded.count == 192000 else { throw RVCError.invalid("Unexpected speech features") }
            features = encoded
            tracks.removeAll()
            last = source
        }
        let pitchStart = clock.systemUptime
        let label = neural ? "RMVPE" : "YIN"
        let reused = tracks[neural] != nil
        if !reused {
            progress("Measuring pitch · " + label)
            tracks[neural] = try detect(source,neural:neural)
        }
        guard let contour = tracks[neural] else { throw RVCError.invalid("Pitch unavailable") }
        let pitchTime = clock.systemUptime-pitchStart
        let voiced = contour.filter { $0 > 0 }.sorted()
        guard voiced.count >= 10 else { throw RVCError.invalid("Pitch unclear. Try a normal speaking voice closer to the microphone.") }
        let median = voiced[voiced.count/2]
        let target: Float = voice.hasPrefix("M") ? 125 : 205
        let offset: Float = automatic ? max(-12,min(12,12*log2(target/median))) : 0
        let shift = max(-16,min(16,offset+semitones))
        let scale = pow(Float(2),shift/12)
        let curve = expressive ? Self.accents(contour,median:median) : contour
        let pitch = curve.map { min(900,$0*scale) }
        let analyzed = clock.systemUptime
        progress("Converting · " + voice)
        if selected != voice || decoder == nil {
            decoder = nil
            decoder = try session(voice)
            selected = voice
        }
        guard let decoder else { throw RVCError.invalid("Voice unavailable") }
        var y = try run(decoder,features + pitch + [strength])
        guard y != source else { throw RVCError.invalid("Unconverted audio blocked") }
        if expressive && y.count == source.count && y != source { y = Self.dynamics(source,y) }
        let peak = y.reduce(Float.zero) { max($0,abs($1)) }
        guard y.count == 110250, y != source, peak > 0.0001 else { throw RVCError.invalid("Invalid conversion. No audio played.") }
        let gain = min(8,0.86/peak)
        let pitchInfo = reused ? "cached" : String(format:"%.3f s",pitchTime)
        let analysis = cached ? "cached" : String(format:"%.2f s",pitchStart-start)
        report = label + " · Pitch " + pitchInfo + String(format:" · %.0f Hz · %+.1f st\nSpeech %@ · Voice %.2f s",median,shift,analysis,clock.systemUptime-analyzed)
        return y.map { $0*gain }
    }
}
