import Foundation
import CoreML

// Fixed five-second OpenVoice V2 preview with alignment padding.
// Call on a serial worker, never on the real-time audio callback.
final class NeuralVoiceEngine {
    enum EngineError: Error { case missingModel, invalidShape, invalidOutput }
    private let model: MLModel
    let sampleCount: Int
    let sampleRate = 22050

    init(sampleCount: Int, resource: String = "Tone") throws {
        guard sampleCount > 0 else { throw EngineError.invalidShape }
        self.sampleCount = sampleCount
        guard let url = Bundle.main.url(forResource: resource, withExtension: "mlmodelc") else {
            throw EngineError.missingModel
        }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        model = try MLModel(contentsOf: url, configuration: config)
    }

    func convert(_ samples: [Float], preset: String, amount: Float, custom: Data?) throws -> [Float] {
        guard samples.count == sampleCount else { throw EngineError.invalidShape }
        let input = try MLMultiArray(shape: [1, 1, NSNumber(value: sampleCount)], dataType: .float32)
        for i in samples.indices { input[i] = NSNumber(value: samples[i].isFinite ? samples[i] : 0) }
        let embedding: Data
        if let custom {
            embedding = custom
        } else {
            guard let url = Bundle.main.url(forResource: preset, withExtension: "voice") else { throw EngineError.missingModel }
            embedding = try Data(contentsOf: url)
        }
        guard amount >= 0.10 && amount <= 1 else { throw EngineError.invalidShape }
        guard embedding.count == 256 * MemoryLayout<Float>.size else { throw EngineError.invalidShape }
        let style = try MLMultiArray(shape: [1,256,1], dataType: .float32)
        embedding.copyBytes(to: style.dataPointer.assumingMemoryBound(to: UInt8.self), count: embedding.count)
        let strength = try MLMultiArray(shape: [1,1,1], dataType: .float32)
        strength[0] = NSNumber(value: amount)
        let variation = try MLMultiArray(shape: [1,1,1], dataType: .float32)
        variation[0] = NSNumber(value: custom != nil ? 0.5 : (["Amber","Noir","Velvet","Iris","Lena","Maya","Elle"].contains(preset) ? 0.7 : 1.0))
        let features = try MLDictionaryFeatureProvider(dictionary: ["variation": MLFeatureValue(multiArray: variation), "audio": MLFeatureValue(multiArray: input), "style": MLFeatureValue(multiArray: style), "strength": MLFeatureValue(multiArray: strength)])
        let prediction = try model.prediction(from: features)
        guard let output = prediction.featureValue(for: "converted")?.multiArrayValue,
              output.count == sampleCount else { throw EngineError.invalidOutput }
        let result = (0..<sampleCount).map { output[$0].floatValue }
        guard result.allSatisfy({ $0.isFinite }) else { throw EngineError.invalidOutput }
        return result
    }

}

// Offline zero-phase low band. Only attenuate unusually loud bass in converted audio.
enum VoiceBalance {
    static func process(_ x: [Float], preset: String) -> [Float] {
        guard ["Bass","Miles","Theo"].contains(preset), x.count >= 441 else { return x }
        let alpha = Float(1 - exp(-2 * Double.pi * 185 / 22050))
        var low = x
        var z: Float = 0
        for i in x.indices { z += alpha * (x[i] - z); low[i] = z }
        for i in x.indices.reversed() { z += alpha * (low[i] - z); low[i] = z }
        var levels = [Float]()
        for start in stride(from: 0, to: x.count, by: 441) {
            let end = min(start + 441, x.count)
            let power = low[start..<end].reduce(Float.zero) { $0 + $1 * $1 }
            levels.append(sqrt(power / Float(end - start)))
        }
        let peak = levels.max() ?? 0
        let active = levels.filter { $0 > peak * 0.08 }.sorted()
        guard active.count >= 5 else { return x }
        let ceiling = active[active.count * 2 / 3] * 1.22
        var cut = levels.map { min(Float(preset == "Bass" ? 0.58 : 0.4), max(0, 1 - ceiling / max(0.000001,$0))) }
        for i in (1..<cut.count).reversed() { cut[i-1] = max(cut[i-1], cut[i] * 0.55) }
        for i in 1..<cut.count { cut[i] = max(cut[i], cut[i-1] * 0.82) }
        var y = x
        for i in x.indices {
            let position = max(0, Float(i)/441 - 0.5)
            let j = Int(position)
            let next = min(j+1, cut.count-1)
            let amount = cut[j] + (cut[next]-cut[j]) * (position-Float(j))
            y[i] -= low[i] * amount
        }
        return y
    }
}

// Compare short-term power only. Playback always comes from the converted buffer.
enum BurstControl {
    static func apply(_ output: [Float], source: [Float]) -> [Float] {
        guard source.count == output.count, source.count >= 441 else { return output }
        func levels(_ samples: [Float]) -> [Float] {
            stride(from: 0, to: samples.count, by: 441).map { start in
                let end = min(start + 441, samples.count)
                let power = samples[start..<end].reduce(Float.zero) { $0 + $1 * $1 }
                return sqrt(power / Float(end - start))
            }
        }
        let before = levels(source)
        let after = levels(output)
        let index = before.count * 9 / 10
        let normal = max(before.sorted()[index], 0.00001)
        let reference = max(after.sorted()[index], 0.00001)
        var gains = [Float]()
        for i in before.indices {
            let nearby = before[max(0,i-1)...min(i+1,before.count-1)].max() ?? 0
            let limit = reference * max(1.15, 1.65 * nearby / normal)
            gains.append(max(0.50, min(1, limit / max(after[i],0.00001))))
        }
        for i in (1..<gains.count).reversed() { gains[i-1] = min(gains[i-1], 0.5 + gains[i]*0.5) }
        for i in 1..<gains.count { gains[i] = min(gains[i], 0.25 + gains[i-1]*0.75) }
        var result = output
        for i in result.indices {
            let pos = max(0, Float(i)/441 - 0.5)
            let j = Int(pos)
            let next = min(j+1,gains.count-1)
            result[i] *= gains[j] + (gains[next]-gains[j])*(pos-Float(j))
        }
        return result
    }
}
