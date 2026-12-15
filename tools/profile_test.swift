import Foundation
import AVFoundation

func sample(_ seconds: Int, silent: Bool = false) throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".wav")
    let rate = seconds == 25 ? 44100 : 48000
    let format = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 2)!
    var settings = format.settings
    settings[AVLinearPCMIsNonInterleaved] = false
    if seconds == 25 {
        settings[AVLinearPCMBitDepthKey] = 16
        settings[AVLinearPCMIsFloatKey] = false
    }
    let file = try AVAudioFile(forWriting: url, settings: settings)
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(seconds * rate))!
    buffer.frameLength = buffer.frameCapacity
    for i in 0..<(seconds * rate) {
        let t = Double(i) / Double(rate)
        let x = silent ? Float.zero : Float(sin(2.0 * Double.pi * 180.0 * t) * 0.25)
        buffer.floatChannelData![0][i] = x
        buffer.floatChannelData![1][i] = x * 0.8
    }
    try file.write(from: buffer)
    return url
}

func check() throws {
    let steady = (0..<44100).map { Float(sin(2.0 * Double.pi * 100.0 * Double($0) / 22050.0)) * 0.1 }
    var surge = steady
    for i in 18000..<24000 { surge[i] *= 3 }
    let balanced = VoiceBalance.process(surge, preset: "Bass")
    func energy(_ values: [Float], _ range: Range<Int>) -> Float {
        values[range].reduce(Float.zero) { $0 + $1 * $1 }
    }
    let ratio = energy(balanced, 19000..<23000) / energy(surge, 19000..<23000)
    precondition(ratio < 0.6 && ratio > 0.1)
    precondition(abs(energy(balanced, 2000..<8000) / energy(steady, 2000..<8000) - 1) < 0.01)
    print("PASS bass surge power ratio", ratio)
    let fixed = BurstControl.apply(surge,source: steady)
    precondition(energy(fixed,19000..<20000) <= energy(surge,19000..<20000))
    var spike = steady
    for i in 18000..<20000 { spike[i] *= 4 }
    let limited = BurstControl.apply(spike,source: steady)
    precondition(energy(limited,18500..<19500) < energy(spike,18500..<19500) * 0.5)
    precondition(BurstControl.apply(steady,source: steady) == steady)
    print("PASS transient control and steady bypass")
    let robust = VoiceProfile.consensus([[1,1],[1.01,1],[10,10]])
    precondition(abs(robust[0] - 1) < 0.02 && abs(robust[1] - 1) < 0.02)
    print("PASS profile outlier suppression")
    let short = try sample(9)
    let quiet = try sample(10, silent: true)
    let long = try sample(25)
    defer { try? FileManager.default.removeItem(at: long) }
    let profile25 = try VoiceProfile.fromFile(long)
    precondition(profile25.count == 1024)
    fputs("PASS 25s stereo PCM16 WAV import\n", stderr)
    let valid = try sample(10)
    defer { for url in [short,quiet,valid] { try? FileManager.default.removeItem(at: url) } }
    do { _ = try VoiceProfile.fromFile(short); fatalError("Short input accepted") }
    catch ProfileFailure.tooShort {}
    do { _ = try VoiceProfile.fromFile(quiet); fatalError("Silent input accepted") }
    catch ProfileFailure.weak {}
    fputs("PASS short and silent file rejection\n", stderr)
    let bytes = try VoiceProfile.fromFile(valid)
    precondition(bytes.count == 1024)
    fputs("PASS 10s stereo import\n", stderr)
    let old = try NamedVoice.read(bytes)
    let second = NamedVoice(id: UUID(), name: "Second", data: profile25)
    let restored = try NamedVoice.read(JSONEncoder().encode(old+[second]))
    precondition(restored.count == 2 && restored[0].data == bytes && restored[1].name == "Second" && restored[1].id == second.id)
    print("PASS legacy and named profiles")
    let engine = try NeuralVoiceEngine(sampleCount: 431 * 256)
    let data = try Data(contentsOf: URL(fileURLWithPath: "ov/India.f32"))
    var x = [Float](repeating: 0, count: 431 * 256)
    _ = x.withUnsafeMutableBytes { data.copyBytes(to: $0) }
    for amount: Float in [0.10,0.65,1.0] {
    let output = try engine.convert(x, preset: "Custom", amount: amount, custom: bytes)
    precondition(output.count == x.count && output != x && output.contains { abs($0) > 0.0001 })
    }
    print("PASS Swift profile import, duration, silence and custom conversion")
}
try check()
