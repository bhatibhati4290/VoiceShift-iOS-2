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
        init(_ path: String) throws {
            guard let value = seed_open(path) else { throw SeedError.invalid(String(cString: seed_error())) }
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
        guard count > 0 else { throw SeedError.invalid(String(cString: seed_error())) }
        output.removeLast(output.count - Int(count))
        guard output.allSatisfy({ $0.isFinite }) else { throw SeedError.invalid("Invalid model output.") }
        return output
    }
    func convert(source: [Float], reference: [Float], steps: Int, progress: (String) -> Void) throws -> [Float] {
        guard source.count == 110250, reference.count == 110250, (1...12).contains(steps) else { throw SeedError.invalid("Unexpected duration.") }
        progress("Analyzing speech")
        var input: [Float] = try autoreleasepool {
            let content = try session("Content")
            let first = try run(content, source)
            let second = try run(content, reference)
            return first + second
        }
        progress("Reading reference tone")
        input += try autoreleasepool { try run(session("Profile"), reference) }
        let noise = try Data(contentsOf: directory.appendingPathComponent("noise.bin"))
        var state = noise.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        try autoreleasepool {
            let step = try session("Step")
            for index in 0..<steps {
                progress("Converting · \(index+1) of \(steps)")
                state = try autoreleasepool {
                    let times: [Float] = [Float(index) / Float(steps), 1 / Float(steps)]
                    return try run(step,input + state + times)
                }
            }
        }
        progress("Synthesizing")
        let audio = try autoreleasepool { try run(session("Decode"),state) }
        guard (108000...112000).contains(audio.count), audio != source, audio != reference else { throw SeedError.invalid("Unexpected conversion output.") }
        let peak = audio.reduce(Float.zero) { max($0,abs($1)) }
        guard peak > 0.0001 else { throw SeedError.invalid("Silent output. Try a clearer reference.") }
        let gain = min(6,0.85 / peak)
        return audio.map { $0 * gain }
    }
}
