import CoreML
#if os(iOS)
import os
#endif
import Foundation
struct XError: LocalizedError {
    let reason:String
    init(_ reason:String) { self.reason=reason }
    var errorDescription:String? { reason }
}

final class RVCEngine {
    static let names=["speaker_encoder","semantic_tokenizer","sac_encoder","converter","sac_decoder","flashsr"]
    let dir:URL
    let filters:[Float]
    var report=""
    init(_ dir:URL) throws {
        self.dir=dir
        #if os(iOS)
        let root=Bundle.main.bundleURL
        #else
        let root=dir
        #endif
        let data=try Data(contentsOf:root.appendingPathComponent("filters.bin"))
        guard data.count==1134992*4 else { throw XError("Invalid X-VC filters") }
        filters=data.withUnsafeBytes { Array($0.bindMemory(to:Float.self)) }
    }
    func spec(_ op:Int32,_ x:[Float])->[Float]{
        let count=op==0 ? ((x.count-400)/160+1)*80 : (op==1 ? (x.count/320+1)*128 : x.count/160*128)
        var output=[Float](repeating:0,count:count)
        _=features(op,x,Int32(x.count),filters,&output)
        return output
    }
    private var codecs = [Int:MLModel]()
    private var warm = [Int:UnsafeMutableRawPointer]()
    private var retain = false
    private var accelerated = false
    private var disabled = Set<Int>()
    deinit { releaseModels() }
    func releaseModels() {
        for ptr in warm.values { seed_close(ptr) }
        warm.removeAll()
        codecs.removeAll()
    }
    private func room(_ mb:Int) -> Bool {
        #if os(iOS)
        return os_proc_available_memory() > mb*1048576
        #else
        return true
        #endif
    }
    private func nativeBatch(_ op:Int,_ rows:[[Float]],_ count:Int,_ progress:(String)->Void)throws->[[Float]] {
        let label = op == 2 ? "Encoder" : "Decoder"
        let start = ProcessInfo.processInfo.systemUptime
        let model:MLModel
        if let stored = codecs[op] { model = stored }
        else {
            progress(label+" · opening native model")
            let config = MLModelConfiguration()
            config.computeUnits = .all
            model = try MLModel(contentsOf:dir.appendingPathComponent(Self.names[op]+".mlmodelc"), configuration:config)
            if retain && room(500) { codecs[op] = model }
        }
        let ready = ProcessInfo.processInfo.systemUptime
        let input = try MLMultiArray(shape:op == 2 ? [1,1,38400] : [1,1024,120],dataType:.float32)
        let features = try MLDictionaryFeatureProvider(dictionary:["signal":MLFeatureValue(multiArray:input)])
        var result = [[Float]]()
        for (i,row) in rows.enumerated() {
            try Task.checkCancellation()
            progress(label+" · native \(i+1)/\(rows.count)")
            guard row.count == input.count else { throw XError("Wrong codec input size") }
            let out:[Float] = try autoreleasepool {
                row.withUnsafeBufferPointer { input.dataPointer.assumingMemoryBound(to:Float.self).update(from:$0.baseAddress!,count:row.count) }
                guard let a = try model.prediction(from:features).featureValue(for:"decoded")?.multiArrayValue, a.dataType == .float32, a.count == count else { throw XError("Invalid codec output") }
                let strides = a.strides.map{$0.intValue}
                let channels = op == 2 ? 1024 : 1
                let width = count/channels
                guard strides.count == 3 && strides[2] == 1 else { throw XError("Unexpected codec strides") }
                let ptr = a.dataPointer.assumingMemoryBound(to:Float.self)
                var values = [Float]()
                values.reserveCapacity(count)
                for c in 0..<channels {
                    values.append(contentsOf:UnsafeBufferPointer(start:ptr+c*strides[1],count:width))
                }
                guard values.allSatisfy({$0.isFinite}) else { throw XError("Nonfinite codec output") }
                return values
            }
            result.append(out)
        }
        timings.append(String(format:"%@ FP16 %.2f + %.2f s",label,ready-start,ProcessInfo.processInfo.systemUptime-ready))
        return result
    }
    var coreRequested = false
    private var fallback = [String]()
    private var cachedRef = [Float]()
    private var cachedBlend = false
    private var cachedCond = [Float]()
    private var cachedEmb = [Float]()
    private var lastWave = [Float]()
    private var lastEnhanced = [Float]()
    private var timings = [String]()
    var enhancementReport = ""
    var referenceHit = false
    func batch(_ op:Int,_ rows:[[Float]],_ count:Int,_ progress:(String)->Void)throws->[[Float]] {
        if coreRequested && !disabled.contains(op) && (op == 2 || op == 4) {
            do { return try nativeBatch(op,rows,count,progress) }
            catch {
                try Task.checkCancellation()
                disabled.insert(op)
                codecs.removeValue(forKey:op)
                fallback.append((op == 2 ? "Encoder" : "Decoder") + ": " + String(error.localizedDescription.prefix(155)))
            }
        }
        return try execute(op,rows,count,accelerated && op != 0 ? 5 : 0,progress)
    }
    func execute(_ op:Int,_ rows:[[Float]],_ count:Int,_ core:Int32,_ progress:(String)->Void)throws->[[Float]] {
        try Task.checkCancellation()
        let label=["Reference","Words","Audio","Voice","Synthesis","FlashSR"][op]
        let begin = ProcessInfo.processInfo.systemUptime
        progress(label+" · loading")
        let path=dir.appendingPathComponent(Self.names[op]+".onnx").path
        let ptr:UnsafeMutableRawPointer
        if let cached = warm[op] { ptr = cached }
        else {
            if !room(op == 1 ? 3000 : op == 3 ? 1600 : 700) { releaseModels() }
            guard let session=seed_open(path,core) else {throw XError(label+": "+String(cString:seed_error()))}
            ptr = session
            if retain && op != 0 && room(op == 1 ? 1750 : 600) { warm[op] = session }
        }
        let loaded = ProcessInfo.processInfo.systemUptime
        defer {
            if warm[op] == nil { seed_close(ptr) }
            if op != 5 {
                timings.append(String(format:"%@ %.2f + %.2f s",label,loaded-begin,ProcessInfo.processInfo.systemUptime-loaded))
            }
        }
        var out=[[Float]]()
        for (i,row) in rows.enumerated() {
            try Task.checkCancellation()
            progress("\(label) · \(i+1)/\(rows.count)")
            var v=[Float](repeating:0,count:count)
            guard seed_run(ptr,Int32(op),row,Int64(row.count),&v,Int32(count))==Int32(count) else {throw XError(label+": "+String(cString:seed_error()))}
            guard v.allSatisfy({$0.isFinite}) else {throw XError("Invalid "+label)}
            out.append(v)
        }
        return out
    }
    func enhance(_ x:[Float]) throws -> [Float] {
        guard !x.isEmpty, x.count % 16000 == 0 else { throw XError("Unexpected input duration") }
        if x == lastWave {
            enhancementReport = "FlashSR · cached"
            return lastEnhanced
        }
        let start = ProcessInfo.processInfo.systemUptime
        let pad = [Float](repeating:0,count:1600)
        let padded = pad+x+pad
        let rows = stride(from:0,to:x.count,by:16000).map { Array(padded[$0..<($0+19200)]) }
        let result = try batch(5,rows,57600,{_ in})
        // Preserve X-VC speech through band-limited interpolation. Only use
        // FlashSR above the original band, with a local energy ceiling.
        func lowpass(_ hz: Double) -> [Float] {
            var taps = [Double]()
            for k in -48...48 {
                let p = Double.pi*Double(k)
                let a = k == 0 ? hz/24000 : sin(p*hz/24000)/p
                taps.append(a*(0.42+0.5*cos(p/48)+0.08*cos(p/24)))
            }
            let total = taps.reduce(0,+)
            return taps.map{Float($0/total)}
        }
        let interp = lowpass(8000)
        let reject = lowpass(8800)
        var y = [Float]()
        var speech:Float = 0, detail:Float = 0, mix:Float = 0
        for (j,row) in result.enumerated() {
            try Task.checkCancellation()
            let origin = j*16000+1600
            for t in 0..<48000 {
                let i = t+4800
                var base:Float = 0, low:Float = 0
                for k in stride(from:t%3,to:97,by:3) {
                    base += padded[origin+(t+48-k)/3]*interp[k]
                }
                base *= 3
                for k in 0..<97 { low += row[i+48-k]*reject[k] }
                let high = row[i]-low
                speech += 0.002*(base*base-speech)
                detail += 0.002*(high*high-detail)
                let cap = min(Float(0.85),0.20*sqrt(max(0,speech)/(max(0,detail)+1e-9)))
                mix += 0.005*(cap-mix)
                y.append(base+high*mix)
            }
        }
        let e = y.reduce(Float.zero){$0+$1*$1}
        let peak = y.reduce(Float.zero){max($0,abs($1))}
        guard e.isFinite, e > 0.000001 else { throw XError("Invalid neural output") }
        let gain = min(0.95/peak,sqrt(3*x.reduce(Float.zero){$0+$1*$1}/e))
        lastWave = x
        lastEnhanced = y.map{$0*gain}
        enhancementReport = String(format:"FlashSR · %.2f s", ProcessInfo.processInfo.systemUptime-start)
        return lastEnhanced
    }
    func clean(_ x:[Float])->[Float] {
        var a=0.0,b=0.0
        let k=tan(Double.pi*40/16000), norm=1/(1+sqrt(2.0)*k+k*k)
        let c=2*(k*k-1)*norm, d=(1-sqrt(2.0)*k+k*k)*norm
        let y=x.map { v -> Float in
            let t=Double(v)*norm, s=t+a
            a=b-2*t-c*s
            b=t-d*s
            return Float(s)
        }
        let gain=0.85/max(0.001,y.reduce(Float.zero){max($0,abs($1))})
        return y.map{$0*gain}
    }
    func prepareVoice(_ reference:[Float],_ prepared:Bool,_ blend:Bool,_ core:Bool,_ fast:Bool,_ progress:(String)->Void)throws {
        if fast != accelerated || core != coreRequested || !fast { releaseModels() }
        accelerated = fast
        retain = fast
        disabled.removeAll()
        coreRequested = core
        fallback = []
        timings = []
        lastWave = []
        lastEnhanced = []
        let voice=Array(reference.prefix(128000))
        let ref=prepared ? voice : clean(voice)
        referenceHit = cachedRef == ref && cachedBlend == blend
        var cond = cachedCond
        var emb = cachedEmb
        if !referenceHit {
        cond=spec(1,ref)
        var rows = [spec(0,ref)]
        if blend && ref.count == 128000 {
            rows += [spec(0,Array(ref.prefix(80000))),spec(0,Array(ref.suffix(80000)))]
        }
        let vectors = try batch(0,rows,192,progress)
        emb = vectors[0]
        if vectors.count == 3 {
            let magnitude = sqrt(emb.reduce(Float.zero){$0+$1*$1})
            for i in emb.indices { emb[i] = emb[i]*0.5 + (vectors[1][i]+vectors[2][i])*0.25 }
            let scale = magnitude / max(1e-8,sqrt(emb.reduce(Float.zero){$0+$1*$1}))
            emb = emb.map{$0*scale}
        }
        cachedRef = ref
        cachedBlend = blend
        cachedCond = cond
        cachedEmb = emb
        }
    }

    var liveBackend:String { fallback.isEmpty ? "Core ML codec" : "CPU fallback" }
    func liveWindow(_ input:[Float]) throws -> [Float] {
        guard input.count == 38400, !cachedEmb.isEmpty else { throw XError("Prepare a voice first") }
        timings.removeAll(keepingCapacity:true)
        let peak = input.reduce(Float.zero){max($0,abs($1))}
        let x = clean(input).map { $0 * min(1,peak*18) }
        let ids = try batch(1,[spec(2,x)],30,{_ in})[0]
        let z = try batch(2,[x],122880,{_ in})[0]
        let value = try batch(3,[ids+z+cachedCond+cachedEmb],122880,{_ in})
        let wave = try batch(4,value,38400,{_ in})[0]
        guard wave.count == 38400, wave.allSatisfy({$0.isFinite}) else { throw XError("Invalid live output") }
        return wave
    }

    func convert(source:[Float],reference:[Float],full:Bool=true,prepared:Bool=false,longer:Bool=false,blend:Bool=false,core:Bool=false,fast:Bool=false,stress:Bool=false,progress:(String)->Void)throws->[Float]{
        guard [80000,240000].contains(source.count),reference.count>=80000 else {throw XError("Invalid clip length")}
        if stress && !fast { throw XError("Enable Fast for the throughput test") }
        let clock=ProcessInfo.processInfo
        let t=clock.systemUptime
        try prepareVoice(reference,prepared,blend,core,fast,progress)
        let cond = cachedCond, emb = cachedEmb
        let step = longer ? 30720 : 25600
        let left = 34560-step
        let pad=[Float](repeating:0,count:left)+(prepared ? source : clean(source))+[Float](repeating:0,count:38400)
        let windows=stride(from:0,to:source.count,by:step).map { Array(pad[$0..<$0+38400]) }
        let t1=clock.systemUptime
        var waves = [[Float]]()
        var tokenTime = 0.0
        var summary = ""
        if stress {
            let runs = max(2,Int(ceil(30.0*16000/Double(step))))
            var times = [Double]()
            var first = 0.0
            for i in 0...runs {
                try Task.checkCancellation()
                progress(i == 0 ? "Warming up…" : "Testing chunk \(i)/\(runs)")
                let window = windows[i % windows.count]
                let start = clock.systemUptime
                let ids = try batch(1,[spec(2,window)],30,{_ in})[0]
                tokenTime += clock.systemUptime-start
                let z = try batch(2,[window],122880,{_ in})[0]
                let value = try batch(3,[ids+z+cond+emb],122880,{_ in})
                let wave = try batch(4,value,38400,{_ in})[0]
                let elapsed = clock.systemUptime-start
                if i == 0 { first = elapsed }
                else { times.append(elapsed) }
                if i < windows.count { waves.append(wave) }
                if i == 1 { timings.append("Remaining chunk times summarized above") }
                if i >= 2 { timings = Array(timings.prefix(9)) }
            }
            let budget = Double(step)/16000
            let mean = times.reduce(0,+)/Double(runs)
            summary = String(format:"Warm-up %.2f s · %d chunks\nMean %.2f · worst %.2f · budget %.2f s\n%.2f× duration · %d late chunks", first,runs,mean,times.max()!,budget,mean/budget,times.filter{$0>budget}.count)
        } else {
        let ids=try batch(1,windows.map{spec(2,$0)},30,progress)
        tokenTime=clock.systemUptime-t1
        let z=try batch(2,windows,122880,progress)
        var args=[[Float]]()
        for i in z.indices {args.append(ids[i]+z[i]+cond+emb)}
        let values=try batch(3,args,122880,progress)
        waves=try batch(4,values,38400,progress)
        }
        var y=[Float]()
        for (i,w) in waves.enumerated(){
            if i>0 && full {
                let pos=y.count-320
                for j in 0..<320 {
                    let weight=Float(j)/320
                    y[pos+j]=y[pos+j]*(1-weight)+w[left-320+j]*weight
                }
            }
            y.append(contentsOf:w[left..<34560])
        }
        y.removeLast(y.count-source.count)
        let peak=y.reduce(Float.zero){max($0,abs($1))}
        guard peak>0.0001, y != source else { throw XError("Conversion produced no usable audio") }
        let end=clock.systemUptime
        report=String(format:"X-VC · %.2f s total\nReference %.2f s · Tokens %.2f s · Audio %.2f s",end-t,t1-t,tokenTime,end-t1-tokenTime)
        report += referenceHit ? "\nReference cached" : "\nReference computed"
        report += String(format:" · %.2f× duration", (end-t)*16000/Double(source.count))
        if stress { report = summary + "\nRepeated windows · no playback effects" }
        if core { report += fallback.isEmpty ? "\nNative Core ML codec · FP16" : "\nCPU fallback · " + fallback.joined(separator:"\n") }
        report += "\nLoad + run\n" + timings.joined(separator:"\n")
        return prepared ? y : y.map{$0*min(60,0.85/peak)}
    }
}
