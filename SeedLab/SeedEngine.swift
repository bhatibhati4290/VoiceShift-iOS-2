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
    func convert(source: [Float], reference: [Float], steps: Int, accelerated: Bool = false, progress: (String) -> Void) throws -> [Float] {
        guard source.count == 110250, [110250,220500].contains(reference.count), (1...12).contains(steps) else { throw SeedError.invalid("Unexpected duration.") }
        let start = ProcessInfo.processInfo.systemUptime
        let long = reference.count == 220500
        let hit = previous == reference && !encoded.isEmpty
        let chunks = stride(from: 0, to: reference.count, by: 110250).map { Array(reference[$0..<($0+110250)]) }
        progress(hit ? "Analyzing speech · cached voice" : "Preparing reference")
        var features = [Float]()
        let first: [Float] = try autoreleasepool {
            let content = try session("Content")
            let current = try run(content, source)
            if !hit {
                for block in chunks { features += try run(content, block) }
            }
            return current
        }
        if !hit {
            try autoreleasepool {
                let profile = try session("Profile")
                for block in chunks { features += try run(profile, block) }
            }
            encoded = features
            previous = reference
        }
        let input = first + encoded
        let analyzed = ProcessInfo.processInfo.systemUptime
        let noise = try Data(contentsOf: directory.appendingPathComponent("noise.bin"))
        var state = noise.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        try autoreleasepool {
            let name = long ? "Step10" : "Step"
            let key = name + (accelerated ? "ml" : "cpu")
            if stepKey != key { cachedStep = nil }
            if cachedStep == nil {
                cachedStep = try session(name, accelerated: accelerated)
                stepKey = key
            }
            guard let step = cachedStep else { throw SeedError.invalid("Missing diffusion model") }
            for index in 0..<steps {
                progress("Converting · \(index+1) of \(steps)")
                state = try autoreleasepool {
                    let times: [Float] = [Float(index) / Float(steps), 1 / Float(steps)]
                    return try run(step,input + state + times)
                }
            }
        }
        progress("Synthesizing")
        let synthesized = ProcessInfo.processInfo.systemUptime
        if decoder == nil { decoder = try session("Decode") }
        guard let decoder else { throw SeedError.invalid("Missing decoder") }
        let audio = try run(decoder,state)
        let end = ProcessInfo.processInfo.systemUptime
        report = (hit ? "Cached" : "Fresh") + (long ? " 10 s" : " 5 s") + (accelerated ? " · Core ML requested" : " · CPU")
        report += String(format:"\nAnalysis %.2fs · Steps %.2fs · Audio %.2fs", analyzed-start, synthesized-analyzed, end-synthesized)
        guard (108000...112000).contains(audio.count), audio != source, audio != reference else { throw SeedError.invalid("Unexpected conversion output.") }
        let peak = audio.reduce(Float.zero) { max($0,abs($1)) }
        guard peak > 0.0001 else { throw SeedError.invalid("Silent output. Try a clearer reference.") }
        let gain = min(6,0.85 / peak)
        return audio.map { $0 * gain }
    }
}
