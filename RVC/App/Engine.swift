import Foundation
import Accelerate

final class Engine {
    let base: URL
    let env: ORTEnv
    let options: ORTSessionOptions
    var times = [String]()
    init(_ url:URL) throws {
        base = url
        env = try ORTEnv(loggingLevel:.warning)
        options = try ORTSessionOptions()
        try options.setIntraOpNumThreads(3)
        try options.setGraphOptimizationLevel(.all)
    }
    func array<T>(_ name:String,_ type:T.Type) throws -> [T] {
        let d = try Data(contentsOf:base.appendingPathComponent(name),options:.mappedIfSafe)
        return d.withUnsafeBytes { Array($0.bindMemory(to:T.self)) }
    }
    func tensor<T>(_ values:[T],_ shape:[Int],_ type:ORTTensorElementDataType = .float) throws -> ORTValue {
        let data = values.withUnsafeBytes { NSMutableData(bytes:$0.baseAddress!,length:$0.count) }
        return try ORTValue(tensorData:data,elementType:type,shape:shape.map { NSNumber(value:$0) })
    }
    func run(_ name:String,_ inputs:[String:ORTValue]) throws -> [Float] {
        try autoreleasepool {
            let session = try ORTSession(env:env,modelPath:base.appendingPathComponent(name+".onnx").path,sessionOptions:options)
            var feed = inputs
            if let single = inputs[""] {
                guard let key = try session.inputNames().first else { throw Problem("Missing model input") }
                feed = [key:single]
            }
            guard let key = try session.outputNames().first,
                  let value = try session.run(withInputs:feed,outputNames:Set([key]),runOptions:nil)[key] else { throw Problem(name+" produced no output") }
            let data = try value.tensorData()
            let values = Array(UnsafeBufferPointer(start:data.bytes.assumingMemoryBound(to:Float.self),count:data.length/4))
            guard values.allSatisfy({$0.isFinite}) else { throw Problem(name+" returned invalid data") }
            return values
        }
    }
    func retrieve(_ x:[Float],_ hz:[Float],_ mix:Float) throws -> [Float] {
        let centers = try array("Retrieval/centroids.bin",Float.self)
        let vectors = try array("Retrieval/vectors.bin",Float.self)
        let offsets = try array("Retrieval/offsets.bin",Int32.self).map { Int($0) }
        guard offsets.first == 0, offsets.last == 37143, (0..<952).allSatisfy({offsets[$0]<offsets[$0+1]}) else { throw Problem("Invalid retrieval offsets") }
        var out = [Float](repeating:0,count:hz.count*768)
        x.withUnsafeBufferPointer { src in
            centers.withUnsafeBufferPointer { c in
                vectors.withUnsafeBufferPointer { v in
                    for row in 0..<((hz.count+1)/2) {
                        let p = src.baseAddress! + row*768
                        func distance(_ ptr:UnsafePointer<Float>) -> Float {
                            var d:Float = 0
                            vDSP_distancesq(p,1,ptr,1,&d,768)
                            return d
                        }
                        var best = Float.infinity, cluster = 0
                        for i in 0..<952 {
                            let d = distance(c.baseAddress! + i*768)
                            if d < best { best=d; cluster=i }
                        }
                        var candidates = [(Int,Float)]()
                        for i in offsets[cluster]..<offsets[cluster+1] {
                            candidates.append((i,distance(v.baseAddress! + i*768)))
                        }
                        candidates.sort { $0.1 < $1.1 }
                        var sum:Float = 0
                        var avg = [Float](repeating:0,count:768)
                        for (i,d) in candidates.prefix(8) {
                            let inv:Float = 1/max(1e-8,d)
                            let w = inv*inv
                            sum += w
                            let vec = v.baseAddress! + i*768
                            for j in 0..<768 { avg[j] += vec[j]*w }
                        }
                        for t in row*2..<min(row*2+2,hz.count) {
                            let a:Float = hz[t] > 0 ? mix : mix*0.33
                            for j in 0..<768 { out[t*768+j] = p[j]*(1-a)+a*avg[j]/sum }
                        }
                    }
                }
            }
        }
        return out
    }
    func convert(_ raw:[Float],shift:Int,mix:Float) throws -> ([Float],String) {
        let start = ProcessInfo.processInfo.systemUptime
        var last = start
        func mark(_ name:String) {
            let now = ProcessInfo.processInfo.systemUptime
            times.append(name + String(format:" %.2fs",now-last))
            last = now
        }
        let x = try DSP.prepare(raw)
        let features = try run("ContentVec",["":tensor(x,[1,x.count])])
        mark("Speech")
        let (mel,pad) = try DSP.mel(x,array("RMVPE_MelBasis.bin",Float.self))
        let scores = try run("RMVPE",["":tensor(mel,[1,128,pad])])
        let n = min(features.count/768*2,x.count/160)
        guard scores.count == pad*360, n >= 201, features.count%768 == 0 else { throw Problem("Unexpected frame count") }
        let (pitch,hz) = DSP.pitch(scores,n,shift)
        mark("Pitch")
        let phone = try retrieve(features,hz,mix)
        mark("Retrieval")
        let audio = try run("VoiceShift",[
            "phone":tensor(phone,[1,n,768]),
            "phone_lengths":tensor([Int64(n)],[1],.int64),
            "sid":tensor([Int64(0)],[1],.int64),
            "rate":tensor([Float(1)],[1]),
            "pitch":tensor(pitch,[1,n],.int64),
            "nsff0":tensor(hz,[1,n])
        ])
        mark("Generator")
        guard audio.count > 80000 else { throw Problem("Output too short") }
        let trimmed = audio.dropFirst(40000).dropLast(40000)
        let peak = trimmed.reduce(Float(0)) { max($0,abs($1)) }
        guard peak > 0 else { throw Problem("Silent conversion") }
        let gain = min(1,0.99/peak)
        let seconds = last-start
        times.append(String(format:"Total %.2fs · RTF %.2f",seconds,seconds*16000/Double(raw.count)))
        return (trimmed.map{$0*gain},times.joined(separator:"\n"))
    }
}
