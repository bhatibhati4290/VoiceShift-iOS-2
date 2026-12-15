import Foundation
import OnnxRuntimeBindings

enum SeedError: LocalizedError {
    case invalid(String)
    var errorDescription: String? {
        switch self { case .invalid(let info): return info }
    }
}

final class SeedEngine {
    let directory: URL
    private let env: ORTEnv
    private let options: ORTSessionOptions
    init(_ directory: URL) throws {
        self.directory = directory
        env = try ORTEnv(loggingLevel: .warning)
        options = try ORTSessionOptions()
        try options.setIntraOpNumThreads(2)
        try options.setGraphOptimizationLevel(.basic)
    }
    private func session(_ name: String) throws -> ORTSession {
        try ORTSession(env: env, modelPath: directory.appendingPathComponent(name + ".onnx").path, sessionOptions: options)
    }
    private func run(_ net: ORTSession, _ input: [Float]) throws -> [Float] {
        try Task.checkCancellation()
        let bytes = input.withUnsafeBytes { NSMutableData(bytes: $0.baseAddress, length: $0.count) }
        let tensor = try ORTValue(tensorData: bytes, elementType: .float, shape: [NSNumber(value: input.count)])
        let outputs = try net.run(withInputs: ["input": tensor], outputNames: ["output"], runOptions: nil)
        guard let value = outputs["output"] else { throw SeedError.invalid("No model output.") }
        let data = try value.tensorData()
        let result = Array(UnsafeBufferPointer(start: data.bytes.assumingMemoryBound(to: Float.self), count: data.length / 4))
        guard !result.isEmpty, result.allSatisfy({ $0.isFinite }) else { throw SeedError.invalid("Invalid model output.") }
        return result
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
