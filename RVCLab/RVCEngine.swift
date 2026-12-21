import Foundation
enum CompareVC {
    static func level(_ x:[Float]) -> [Float] {
        let peak=x.reduce(Float(0)){max($0,abs($1))}
        let rms=sqrt(x.reduce(Float(0)){$0+$1*$1}/Float(max(1,x.count)))
        let g=min(20,min(0.95/max(peak,0.00001),0.09/max(rms,0.00001)))
        return x.map{$0*g}
    }
    static func process(_ dir:URL,_ ref:[Float],_ x:[Float],_ small:Bool)throws->[[Float]] {
        var error=[CChar](repeating:0,count:1024)
        var y=[Float](repeating:0,count:x.count),z=y,a=y,b=y
        guard hybrid(dir.path,small ? 1:0,ref,Int32(ref.count),x,Int32(x.count),&y,&z,&a,&b,&error)==0 else {
            throw NSError(domain:"Hybrid",code:1,userInfo:[NSLocalizedDescriptionKey:String(cString:error)])
        }
        for w in [y,z,a,b] {
            guard w.allSatisfy({$0.isFinite}),w.contains(where:{abs($0)>0.0001}) else {
                throw NSError(domain:"Hybrid",code:2,userInfo:[NSLocalizedDescriptionKey:"Output is silent or invalid."])
            }
        }
        return [level(y),level(a),level(b),level(z)]
    }
}