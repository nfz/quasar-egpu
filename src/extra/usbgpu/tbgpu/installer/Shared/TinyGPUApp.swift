import SwiftUI

private let dextID = "org.tinygrad.tinygpu.driver2"

@main
struct TinyGPUApp: App {
  private static var runner: TinyGPUCLIRunner?  // prevent dealloc before callback
  private let text: String
  @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate

  init() {
    if CommandLine.arguments.count > 1 {
      Self.runner = TinyGPUCLIRunner(dextID)
      Self.runner?.run(args: CommandLine.arguments) { exit($0.rawValue) }
      dispatchMain()
    }
    let state = TinyGPUCLIRunner.queryDextState(dextID)
    text = "TinyGPU - Remote PCI Device Server\n\n" + TinyGPUCLIRunner.statusText(state)
  }

  var body: some Scene {
    WindowGroup("TinyGPU") {
      ScrollView {
        Text(text).font(.custom("Menlo", size: 11)).frame(maxWidth: .infinity, alignment: .leading).padding(8)
      }
      .frame(width: 500, height: 300).padding()
    }
    .commands { CommandGroup(replacing: .newItem) {} }
  }

}

class AppDelegate: NSObject, NSApplicationDelegate {
  func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
