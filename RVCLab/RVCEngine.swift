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
    private func run(_ net: Net, _ input: [Float], capacity: Int) throws -> [Float] {
        try Task.checkCancellation()
        var output = [Float](repeating: 0, count: capacity)
        let count = seed_run(net.handle, input, Int64(input.count), &output, Int32(capacity))
        guard count > 0 else { throw RVCError.invalid(String(cString: seed_error())) }
        output.removeLast(output.count - Int(count))
        guard output.allSatisfy({ $0.isFinite }) else { throw RVCError.invalid("Invalid model output.") }
        return output
    }

    private func track(_ audio:[Float]) throws -> ([Float],[Float]) {
        let x = [Float](repeating:0,count:512)+audio+[Float](repeating:0,count:512)
        var pitches=[Float](), weights=[Float]()
        var previous:Float=150
        for frame in 0..<250 {
            try Task.checkCancellation()
            let start=frame*320+112
            var d=[Float](repeating:1,count:270)
            var sum:Float=0
            for lag in 1...268 {
                var diff:Float=0
                for k in start..<start+512 {
                    let v=x[k]-x[k+lag]
                    diff += v*v
                }
                sum += diff
                if sum>1e-8 { d[lag]=diff*Float(lag)/sum }
            }
            var best=30
            for lag in 30...267 {
                if d[lag]<d[best] { best=lag }
                if d[lag]<0.15 && d[lag]<=d[lag+1] { best=lag; break }
            }
            let a=d[best-1], b=d[best], c=d[best+1]
            let frac=max(-0.5,min(0.5,0.5*(a-c)/max(1e-6,a+c-2*b)))
            let hz=16000/(Float(best)+frac)
            if b<0.4 { previous=hz }
            pitches.append(previous)
            weights.append(max(0,1-b)*max(0,1-b))
        }
        // Suppress isolated octave jumps without flattening sustained pitch changes.
        let raw=pitches
        for i in 1..<(raw.count-1) {
            let lo=min(raw[i-1],raw[i+1]), hi=max(raw[i-1],raw[i+1])
            if hi < lo*1.15 && (raw[i] > hi*1.55 || raw[i] < lo*0.65) {
                pitches[i]=(lo+hi)*0.5
            }
        }
        return (pitches,weights)
    }

    private var previous = [Float]()
    private var embedding = [Float]()
    private var target = (Float.zero,Float.zero)
    private(set) var report = ""
    private func stats(_ hz:[Float],_ weights:[Float]) throws -> (Float,Float) {
        let total = weights.reduce(0,+)
        guard total > 0.001 else { throw ProfileFailure.weak }
        var mean:Float = 0, variance:Float = 0
        for i in hz.indices { mean += hz[i]*weights[i]/total }
        for i in hz.indices { variance += pow(hz[i]-mean,2)*weights[i]/total }
        return (mean,max(1,sqrt(variance)))
    }
    func convert(source:[Float], reference:[Float], full:Bool = true, progress:(String)->Void) throws -> [Float] {
        guard [80000,240000].contains(source.count),reference.count%80000 == 0,
              (1...6).contains(reference.count/80000) else { throw ProfileFailure.invalid }
        let clock = ProcessInfo.processInfo
        let start = clock.systemUptime
        let cached = previous == reference
        let count = cached ? 0 : reference.count/80000
        let starts = source.count == 80000 ? [0] : [0,53440,106560,160000]
        var windows = (0..<count).map { Array(reference[($0*80000)..<(($0+1)*80000)]) }
        for offset in starts { windows.append(Array(source[offset..<offset+80000])) }
        var tracks = [([Float],[Float])]()
        do {
            
            for i in windows.indices {
                progress("Tracking pitch \(i+1) of \(windows.count)")
                tracks.append(try track(windows[i]))
            }
        }
        let tracked = clock.systemUptime
        var features = [[Float]]()
        do {
            let net = try session("Features")
            for i in windows.indices {
                progress("Analyzing speech \(i+1) of \(windows.count)")
                let f = try run(net,windows[i]+tracks[i].1,capacity:64+249*13)
                guard f.count == 64+249*13 else { throw ProfileFailure.invalid }
                features.append(f)
            }
        }
        if !cached {
            let newTarget = try stats(tracks.prefix(count).flatMap{$0.0},tracks.prefix(count).flatMap{$0.1})
            var voice = [Float](repeating:0,count:64)
            for f in features.prefix(count) {
                for k in voice.indices { voice[k] += f[k]/Float(count) }
            }
            embedding = voice
            target = newTarget
            previous = reference
        }
        let original = try stats(tracks.dropFirst(count).flatMap{$0.0},tracks.dropFirst(count).flatMap{$0.1})
        let analyzed = clock.systemUptime
        let synth = try session("Synth")
        var art = embedding
        for t in 0..<(source.count/320-1) {
            let j = starts.count == 1 ? 0 : (t < 208 ? 0 : (t < 375 ? 1 : (t < 541 ? 2 : 3)))
            let i = j+count, idx = t-starts[j]/320
            let f = features[i], pos = 313+idx*12
            art += f[pos..<pos+12]
            let pitch = tracks[i].0[idx]
            let value = full ? (pitch-original.0)/original.1*target.1+target.0 : pitch*target.0/original.0
            art.append(max(30,min(650,value)))
            art.append(f[64+idx])
        }
        progress("Synthesizing speech")
        var samples = try run(synth,art,capacity:source.count)
        guard samples.count == source.count-320 else { throw ProfileFailure.invalid }
        samples += Array(repeating:0,count:320)

        let peak = samples.reduce(Float.zero) { max($0,abs($1)) }
        guard peak > 0.0001, samples != source, samples != reference else { throw RVCError.invalid("No valid conversion. Playback blocked.") }
        let gain = min(8,0.86/peak)
        let output = samples.map { $0*gain }
        guard output != source, output != reference else { throw ProfileFailure.invalid }
        report = String(format:"SPARC · %.2f s total · %.2f× clip length",clock.systemUptime-start,(clock.systemUptime-start)*16000/Double(source.count)) + (cached ? " · Cached voice" : " · New voice")
        report += String(format:"\nPitch %.2fs · Analysis %.2fs · Synthesis %.2fs",tracked-start,analyzed-tracked,clock.systemUptime-analyzed)
        return output
    }
}
