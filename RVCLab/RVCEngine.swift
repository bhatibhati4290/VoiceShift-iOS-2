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
    private var contour = [Float]()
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

    func convert(source: [Float], voice: String, strength: Float, semitones: Float, automatic: Bool, progress: (String) -> Void) throws -> [Float] {
        guard source.count == 110250, source.allSatisfy({ $0.isFinite }), (0...1).contains(strength) else { throw RVCError.invalid("Invalid phrase") }
        let clock = ProcessInfo.processInfo
        let start = clock.systemUptime
        let cached = source == last
        if !cached {
            progress("Analyzing words and pitch")
            if encoder == nil { encoder = try session("Content") }
            guard let encoder else { throw RVCError.invalid("Missing speech encoder") }
            let encoded = try run(encoder,source)
            guard encoded.count == 192000 else { throw RVCError.invalid("Unexpected speech features") }
            features = encoded
            contour = Self.pitch(source)
            last = source
        }
        let voiced = contour.filter { $0 > 0 }.sorted()
        guard voiced.count >= 10 else { throw RVCError.invalid("Pitch unclear. Try a normal speaking voice closer to the microphone.") }
        let median = voiced[voiced.count/2]
        let target: Float = voice.hasPrefix("M") ? 125 : 205
        let offset: Float = automatic ? max(-12,min(12,12*log2(target/median))) : 0
        let shift = max(-16,min(16,offset+semitones))
        let scale = pow(Float(2),shift/12)
        let pitch = contour.map { min(900,$0*scale) }
        let analyzed = clock.systemUptime
        progress("Converting · " + voice)
        if selected != voice || decoder == nil {
            decoder = nil
            decoder = try session(voice)
            selected = voice
        }
        guard let decoder else { throw RVCError.invalid("Voice unavailable") }
        let y = try run(decoder,features + pitch + [strength])
        let peak = y.reduce(Float.zero) { max($0,abs($1)) }
        guard y.count == 110250, y != source, peak > 0.0001 else { throw RVCError.invalid("Invalid conversion. No audio played.") }
        let gain = min(8,0.86/peak)
        report = (cached ? "Cached" : "Fresh") + String(format:" · %.0f Hz · %+.1f st\nAnalysis %.2f s · Voice %.2f s",median,shift,analyzed-start,clock.systemUptime-analyzed)
        return y.map { $0*gain }
    }
}
