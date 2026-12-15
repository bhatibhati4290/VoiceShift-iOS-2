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
        guard amount >= 0.55 && amount <= 1 else { throw EngineError.invalidShape }
        guard embedding.count == 256 * MemoryLayout<Float>.size else { throw EngineError.invalidShape }
        let style = try MLMultiArray(shape: [1,256,1], dataType: .float32)
        embedding.copyBytes(to: style.dataPointer.assumingMemoryBound(to: UInt8.self), count: embedding.count)
        let strength = try MLMultiArray(shape: [1,1,1], dataType: .float32)
        strength[0] = NSNumber(value: amount)
        let variation = try MLMultiArray(shape: [1,1,1], dataType: .float32)
        variation[0] = NSNumber(value: custom != nil ? 0.5 : (["Amber","Noir","Velvet"].contains(preset) ? 0.7 : 1.0))
        let features = try MLDictionaryFeatureProvider(dictionary: ["variation": MLFeatureValue(multiArray: variation), "audio": MLFeatureValue(multiArray: input), "style": MLFeatureValue(multiArray: style), "strength": MLFeatureValue(multiArray: strength)])
        let prediction = try model.prediction(from: features)
        guard let output = prediction.featureValue(for: "converted")?.multiArrayValue,
              output.count == sampleCount else { throw EngineError.invalidOutput }
        let result = (0..<sampleCount).map { output[$0].floatValue }
        guard result.allSatisfy({ $0.isFinite }) else { throw EngineError.invalidOutput }
        return result
    }

}
