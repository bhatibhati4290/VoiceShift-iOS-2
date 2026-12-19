import Foundation


enum RVCError: LocalizedError {
    case invalid(String)
    var errorDescription: String? {
        switch self { case .invalid(let info): return info }
    }
}

final class RVCEngine {
    let directory: URL
    init(_ directory: URL) throws { self.directory = directory }
    private final class Net {
        let handle: UnsafeMutableRawPointer
        init(_ path: String) throws {
            guard let value = seed_open(path) else { throw RVCError.invalid(String(cString: seed_error())) }
            handle = value
        }
        deinit { seed_close(handle) }
    }
    private func session(_ name: String) throws -> Net {
        try Task.checkCancellation()
        return try Net(directory.appendingPathComponent(name + ".onnx").path)
    }
    private func run(_ net: Net, _ input: [Float], capacity: Int) throws -> [Float] {
        try Task.checkCancellation()
        var output = [Float](repeating: 0, count: capacity)
        let count = seed_run(net.handle, input, Int64(input.count), &output, Int32(capacity))
        guard count > 0 else { throw RVCError.invalid(String(cString: seed_error())) }
        output.removeLast(output.count - Int(count))
        guard output.allSatisfy({ $0.isFinite }) else { throw RVCError.invalid("Invalid model output.") }
        return output
    }

    private var converter: Net?
    private var previous = [Float]()
    private var embedding = [Float]()
    private(set) var report = ""
    func convert(source: [Float], reference: [Float], progress: (String) -> Void) throws -> [Float] {
        let n = 2560
        guard [80000,240000].contains(source.count),reference.count == 80000,
              source.allSatisfy({$0.isFinite}),reference.allSatisfy({$0.isFinite}) else { throw ProfileFailure.invalid }
        let clock = ProcessInfo.processInfo
        let start = clock.systemUptime
        let cached = reference == previous
        if !cached {
            progress("Analyzing target voice")
            let speaker = try run(session("Speaker"),reference,capacity:704)
            guard speaker.count == 704 else { throw ProfileFailure.invalid }
            embedding = speaker
            previous = reference
        }
        let file = directory.appendingPathComponent("state.txt")
        let raw = try String(contentsOf:file,encoding:.utf8)
        guard let size = Int(raw.trimmingCharacters(in:.whitespacesAndNewlines)), (1...2000000).contains(size) else { throw ProfileFailure.invalid }
        if converter == nil { converter = try session("Lite") }
        guard let converter else { throw ProfileFailure.missing }
        let ready = clock.systemUptime
        var state = [Float](repeating:0,count:size)
        var samples = [Float]()
        var times = [Double]()
        for i in stride(from:0,to:source.count,by:n) {
            let before = clock.systemUptime
            if times.count % 10 == 0 { progress("Converting · " + String(i*100/source.count) + "%") }
            let end = min(i+n,source.count)
            var batch = Array(source[i..<end])
            batch += Array(repeating:0,count:n-batch.count)
            batch += embedding
            batch += state
            let result = try run(converter,batch,capacity:n+size)
            guard result.count == n+size else { throw ProfileFailure.invalid }
            samples += result.prefix(end-i)
            state = Array(result.dropFirst(n))
            times.append(clock.systemUptime-before)
        }
        let peak = samples.reduce(Float.zero) { max($0,abs($1)) }
        guard peak > 0.0001, samples != source, samples != reference else { throw RVCError.invalid("No valid conversion. Playback blocked.") }
        let gain = min(8,0.86/peak)
        let output = samples.map { $0*gain }
        guard output != source, output != reference else { throw ProfileFailure.invalid }
        let elapsed = clock.systemUptime-ready
        let p95 = times.sorted()[Int(Double(times.count-1)*0.95)]
        let misses = times.filter { $0>0.16 }.count
        report = (cached ? "Cached voice" : "New voice") + String(format:" · Setup %.2f s\nConversion %.2f s · %.2f× clip length\n160 ms chunks · p95 %.1f ms · %d late",ready-start,elapsed,elapsed*16000/Double(source.count),p95*1000,misses)
        return output
    }
}
