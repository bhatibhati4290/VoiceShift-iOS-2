import Foundation
struct XError: LocalizedError {
    let reason:String
    init(_ s:String){reason=s}
    var errorDescription:String? {reason}
}

final class MeanEngine {
    let block:Int
    let handle: UnsafeMutableRawPointer
    static func embed(_ dir:URL,_ x:[Float]) throws -> [Float] {
        var error = [CChar](repeating:0,count:1024)
        var result = [Float](repeating:0,count:256)
        guard x.count >= 48000, mean_embed(dir.path,x,Int32(x.count),&result,&error)==0,
              result.allSatisfy({$0.isFinite}), result.contains(where:{abs($0)>0.00001}) else {
            throw XError("Voice encoder · " + String(cString:error))
        }
        return result
    }
    init(_ dir:URL,_ vector:[Float],_ mode:Int) throws {
        var error = [CChar](repeating:0,count:1024)
        guard vector.count == 256, let h = mean_create(dir.path,vector,Int32(mode),&error) else {
            throw XError("Converter · " + String(cString:error))
        }
        handle=h
        block=mode==3 ? 1280:2560
    }
    deinit { mean_close(handle) }
    func reset(){mean_reset(handle)}
    func step(_ x:[Float]) throws -> [Float] {
        try Task.checkCancellation()
        guard x.count==block else { throw XError("Incorrect block length") }
        var buffer = [Float](repeating:0,count:3840)
        var error = [CChar](repeating:0,count:1024)
        let n=mean_step(handle,x,&buffer,&error)
        guard n>=0 else {throw XError(String(cString:error))}
        return buffer.prefix(Int(n)).map { v in
            let a=abs(v)
            if a<=0.72 {return v}
            let z=(a-0.72)/0.24
            return (v<0 ? -1:1)*(0.72+0.24*z/(1+z))
        }
    }
    func convert(_ x:[Float]) throws -> [Float] {
        reset()
        var out=[Float]()
        let data=x+[Float](repeating:0,count:12800)
        for s in stride(from:0,through:data.count-block,by:block) {
            out += try step(Array(data[s..<s+block]))
            if out.count>=x.count {break}
        }
        guard out.count>=x.count else {throw XError("Incomplete stream")}
        return Array(out.prefix(x.count))
    }
}
