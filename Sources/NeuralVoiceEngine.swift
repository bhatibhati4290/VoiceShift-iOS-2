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

    func convert(_ samples: [Float], alternate: Bool = false, softer: Bool = false) throws -> [Float] {
        guard samples.count == sampleCount else { throw EngineError.invalidShape }
        let input = try MLMultiArray(shape: [1, 1, NSNumber(value: sampleCount)], dataType: .float32)
        for i in samples.indices { input[i] = NSNumber(value: samples[i].isFinite ? samples[i] : 0) }
        let style = try MLMultiArray(shape: [1,1,1], dataType: .float32)
        style[0] = NSNumber(value: alternate ? 1 : 0)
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

    func convertOrSilence(_ samples: [Float]) -> [Float] {
        (try? convert(samples)) ?? Array(repeating: 0, count: sampleCount)
    }
}
