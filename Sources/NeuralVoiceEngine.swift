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

    func convert(_ samples: [Float], preset: String, softer: Bool = false) throws -> [Float] {
        guard samples.count == sampleCount else { throw EngineError.invalidShape }
        let input = try MLMultiArray(shape: [1, 1, NSNumber(value: sampleCount)], dataType: .float32)
        for i in samples.indices { input[i] = NSNumber(value: samples[i].isFinite ? samples[i] : 0) }
        guard let url = Bundle.main.url(forResource: preset, withExtension: "voice") else { throw EngineError.missingModel }
        let embedding = try Data(contentsOf: url)
        guard embedding.count == 256 * MemoryLayout<Float>.size else { throw EngineError.invalidShape }
        let style = try MLMultiArray(shape: [1,256,1], dataType: .float32)
        _ = embedding.copyBytes(to: style.dataPointer.assumingMemoryBound(to: UInt8.self), count: embedding.count)
        let strength = try MLMultiArray(shape: [1,1,1], dataType: .float32)
        strength[0] = NSNumber(value: Float(softer ? 0.8 : 1))
        let features = try MLDictionaryFeatureProvider(dictionary: ["audio": MLFeatureValue(multiArray: input), "style": MLFeatureValue(multiArray: style), "strength": MLFeatureValue(multiArray: strength)])
        let prediction = try model.prediction(from: features)
        guard let output = prediction.featureValue(for: "converted")?.multiArrayValue,
              output.count == sampleCount else { throw EngineError.invalidOutput }
        let result = (0..<sampleCount).map { output[$0].floatValue }
        guard result.allSatisfy({ $0.isFinite }) else { throw EngineError.invalidOutput }
        return result
    }

}
