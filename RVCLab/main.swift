import Foundation
let dir=URL(fileURLWithPath:CommandLine.arguments[1])
func signal(_ length:Int,_ hz:Double)->[Float] {
    var x=[Float]()
    for i in 0..<length {
        let t=Double(i)/16000
        let a=2*Double.pi*hz*t+sin(t*13)*5
        x.append(Float((sin(a)+0.4*sin(3*a))*0.12*(1+0.5*sin(t*17))))
    }
    return x
}
let ref=signal(400000,195),src=signal(80000,120)
for small in [false,true] {
    let start=Date()
    let z=try CompareVC.process(dir,ref,src,small)
    precondition(z.count==2 && z[0] != z[1])
    for x in z {precondition(x.count==80000 && x.allSatisfy{$0.isFinite && abs($0)<0.951})}
    print("RESULT native compact",small,"elapsed",-start.timeIntervalSinceNow,"samples",z[0].count)
}