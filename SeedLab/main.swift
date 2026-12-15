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

var phrase = signal(155)
for i in 22050..<44100 { phrase[i] *= 0.2 }
let lifted = Levels.lift(phrase)
precondition(abs(lifted[33000]) > abs(phrase[33000]))
precondition(Levels.check(phrase,phrase).hasPrefix("No"))
var dropped = phrase
for i in 55000..<65000 { dropped[i] = 0 }
precondition(Levels.check(phrase,dropped).hasPrefix("Possible"))
print("PASS quiet lift and output dip detection")

let long = try VoiceProfile.select(signal(205) + signal(214) + signal(210), paired: true)
precondition(long.count == 220500)
let cold = try engine.convert(source: signal(135),reference: long,steps: 3) { _ in }
print("PASS long reference", engine.report)
let warm = try engine.convert(source: signal(135),reference: long,steps: 3) { _ in }
precondition(engine.report.hasPrefix("Cached") && cold == warm)
print("PASS cached repeat", engine.report)
let changed = try engine.convert(source: signal(161),reference: long,steps: 3) { _ in }
precondition(engine.report.hasPrefix("Cached") && changed != warm)
print("PASS new source cached reference",engine.report)
if CommandLine.arguments.contains("--probe") {
    do {
        let candidate = try engine.convert(source: signal(161),reference: long,steps: 3,accelerated: true) { _ in }
        print("Core ML probe",candidate.count,engine.report)
    } catch { print("Core ML probe unavailable",error.localizedDescription.prefix(300)) }
}
