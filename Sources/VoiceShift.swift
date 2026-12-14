import SwiftUI
import AVFoundation

@main struct VoiceShiftApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}
struct ContentView: View {
    @State private var status = "Not tested"
    var body: some View {
        VStack(spacing: 20) {
            Text("VoiceShift").font(.largeTitle.bold())
            Text("Development build — neural model not installed")
            Text(status)
            Button("Check microphone permission") {
                AVAudioApplication.requestRecordPermission { granted in
                    DispatchQueue.main.async {
                        status = granted ? "Microphone permission granted" : "Microphone permission denied"
                    }
                }
            }.buttonStyle(.borderedProminent)
        }.padding()
    }
}
