import Foundation
let engine = try SeedEngine(URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true))
func signal(_ frequency: Double) -> [Float] {
    (0..<110250).map { index in
        let t = Double(index)/22050
        let a = 2.0 * Double.pi * frequency * t + 4.0 * sin(12*t)
        let envelope = 0.15 + 0.09 * sin(22*t)
        return Float(envelope * (sin(a) + 0.35 * sin(2*a) + 0.2 * sin(3*a)))
    }
}
let start = Date()
let output = try engine.convert(source: signal(135), reference: signal(205), steps: 5) { print($0) }
print("PASS Seed native runtime", output.count, Date().timeIntervalSince(start))
