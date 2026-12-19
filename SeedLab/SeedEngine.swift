import Foundation


enum SeedError: LocalizedError {
    case invalid(String)
    var errorDescription: String? {
        switch self { case .invalid(let info): return info }
    }
}

final class SeedEngine {
    let directory: URL
    init(_ directory: URL) throws { self.directory = directory }
    private final class Net {
        let handle: UnsafeMutableRawPointer
        init(_ path: String, accelerated: Bool) throws {
            guard let value = seed_open(path, accelerated ? 1 : 0) else { throw SeedError.invalid(String(cString: seed_error())) }
            handle = value
        }
        deinit { seed_close(handle) }
    }
    private var previous: [Float] = []
    private var encoded: [Float] = []
    private var cachedStep: Net?
    private var stepKey = ""
    private var decoder: Net?
    private(set) var report = ""
    private func session(_ name: String, accelerated: Bool = false) throws -> Net {
        try Task.checkCancellation()
        return try Net(directory.appendingPathComponent(name + ".onnx").path, accelerated: accelerated)
    }
    private func run(_ net: Net, _ input: [Float]) throws -> [Float] {
        try Task.checkCancellation()
        var output = [Float](repeating: 0, count: 200000)
        let count = seed_run(net.handle, input, Int64(input.count), &output, 200000)
        guard count > 0 else { throw SeedError.invalid(String(cString: seed_error())) }
        output.removeLast(output.count - Int(count))
        guard output.allSatisfy({ $0.isFinite }) else { throw SeedError.invalid("Invalid model output.") }
        return output
    }
    private var take = [Float]()
    private var codes = [[Float]]()
    func convert(source: [Float], reference: [Float], steps: Int, accelerated: Bool = false, fast: Bool = false, progress: (String) -> Void) throws -> [Float] {
        guard [110250,330750].contains(source.count), [110250,220500].contains(reference.count), (1...12).contains(steps) else { throw SeedError.invalid("Unexpected duration.") }
        let start = ProcessInfo.processInfo.systemUptime
        let long = reference.count == 220500
        let hit = previous == reference && !encoded.isEmpty
        let chunks = stride(from: 0, to: reference.count, by: 110250).map { Array(reference[$0..<($0+110250)]) }
        progress(hit ? "Analyzing speech · cached voice" : "Preparing reference")
        let offsets = source.count == 110250 ? [0] : [0,73647,146853,220500]
        let reuse = take == source && codes.count == offsets.count
        var features = [Float]()
        if !reuse || !hit {
            try autoreleasepool {
                let content = try session("Content")
                if !reuse {
                    var next = [[Float]]()
                    for pos in offsets {
                        next.append(try run(content,Array(source[pos..<(pos+110250)])))
                    }
                    codes = next
                    take = source
                }
                if !hit { for block in chunks { features += try run(content,block) } }
            }
        }
        if !hit {
            try autoreleasepool {
                let profile = try session("Profile")
                for block in chunks { features += try run(profile, block) }
            }
            encoded = features
            previous = reference
        }

        let analyzed = ProcessInfo.processInfo.systemUptime
        let noise = try Data(contentsOf: directory.appendingPathComponent("noise.bin"))
        let initial = noise.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        var joined = [Float](repeating:0,count:source.count)
        var endPos = 0
        var stepTime: Double = 0
        for (part,pos) in offsets.enumerated() {
        let input = codes[part] + encoded
        var state = initial
        let before = ProcessInfo.processInfo.systemUptime
        try autoreleasepool {
            let name = (fast ? "Fast" : "Step") + (long ? "10" : "")
            let key = name + (accelerated ? "ml" : "cpu")
            if stepKey != key { cachedStep = nil }
            if cachedStep == nil {
                cachedStep = try session(name, accelerated: accelerated)
                stepKey = key
            }
            guard let step = cachedStep else { throw SeedError.invalid("Missing diffusion model") }
            for index in 0..<steps {
                progress("Part \(part+1)/\(offsets.count) · \(index+1) of \(steps)")
                state = try autoreleasepool {
                    let times: [Float] = [Float(index) / Float(steps), 1 / Float(steps)]
                    return try run(step,input + state + times)
                }
            }
        }
        progress("Synthesizing")
        stepTime += ProcessInfo.processInfo.systemUptime - before
        if decoder == nil { decoder = try session("Decode") }
        guard let decoder else { throw SeedError.invalid("Missing decoder") }
        var block = try run(decoder,state)
        guard (108000...112000).contains(block.count), block != Array(source[pos..<(pos+110250)]), !chunks.contains(block) else { throw SeedError.invalid("Unexpected conversion output.") }
        if block.count < 110250 { block += Array(repeating:0,count:110250-block.count) }
        if part == 0 { joined.replaceSubrange(0..<110250,with:block.prefix(110250)) }
        else {
            var low = Float.infinity, center = (pos+endPos)/2
            for c in stride(from:pos+6615,to:endPos-6615,by:441) {
                var energy: Float = 0
                for k in (c-441)..<(c+441) { energy += abs(joined[k])+abs(block[k-pos]) }
                if energy < low { low = energy; center = c }
            }
            for i in (center-441)..<(pos+110250) {
                let t = min(1,Float(i-center+441)/882)
                joined[i] += t*t*(3-2*t)*(block[i-pos]-joined[i])
            }
        }
        endPos = pos+110250
        }
        let audio = joined
        guard audio != source, audio != reference else { throw SeedError.invalid("Unconverted audio blocked") }
        let end = ProcessInfo.processInfo.systemUptime
        report = (hit ? "Cached" : "Fresh") + (long ? " 10 s" : " 5 s") + (fast ? " · Fast" : " · Guided")
        report += reuse ? " · Cached phrase" : " · New phrase"
        report += accelerated ? " · Core ML requested" : " · CPU"
        report += String(format:"\nAnalysis %.2fs · Steps %.2fs · Audio %.2fs", analyzed-start, stepTime, end-analyzed-stepTime)
        let peak = audio.reduce(Float.zero) { max($0,abs($1)) }
        guard peak > 0.0001 else { throw SeedError.invalid("Silent output. Try a clearer reference.") }
        let gain = min(6,0.85 / peak)
        return audio.map { $0 * gain }
    }
}
