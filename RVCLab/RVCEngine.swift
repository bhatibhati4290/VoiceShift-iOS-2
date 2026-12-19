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

    private func track(_ net: Net, _ audio: [Float]) throws -> ([Float],[Float]) {
        let padded = Array(repeating:Float.zero,count:512) + audio + Array(repeating:Float.zero,count:512)
        var scores = [Float]()
        for k in stride(from:0,to:500,by:25) {
            var batch = [Float]()
            for i in k..<k+25 {
                let frame = padded[i*160..<i*160+1024]
                let mean = frame.reduce(0,+)/1024
                let centered = frame.map { $0-mean }
                let sd = max(1e-6,sqrt(centered.reduce(Float.zero){ $0+$1*$1 }/1023))
                batch += centered.map { $0/sd }
            }
            let probs = try run(net,batch,capacity:9000)
            guard probs.count == 9000 else { throw ProfileFailure.invalid }
            scores += probs
        }
        let bins = 39...246
        var prev = [Float](repeating:0,count:360)
        var links = [Int](repeating:0,count:scores.count)
        for i in 0..<500 {
            var next = prev
            for j in bins {
                var best = -Float.infinity
                for h in max(39,j-11)...min(246,j+11) {
                    let val = prev[h]+log(Float(12-abs(j-h))/12)
                    if val > best { best = val; links[i*360+j] = h }
                }
                next[j] = best+scores[i*360+j]
            }
            prev = next
        }
        var j = bins.max { prev[$0]<prev[$1] }!
        var hz = [Float](repeating:0,count:500), weights = hz
        for i in (0..<500).reversed() {
            weights[i] = scores[i*360+j]
            hz[i] = 10*pow(2,(1997.3794+Float(j)*20)/1200)
            j = links[i*360+j]
        }
        func pairs(_ v:[Float]) -> [Float] {
            stride(from:0,to:500,by:2).map { (v[$0]+v[$0+1])*0.5 }
        }
        return (pairs(hz),pairs(weights))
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
            let pitch = try session("Pitch")
            for i in windows.indices {
                progress("Tracking pitch \(i+1) of \(windows.count)")
                tracks.append(try track(pitch,windows[i]))
            }
        }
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
        return output
    }
}
