import AVFoundation
import SwiftUI
import WebKit

/// Shows a saved lesson: the guitar player page (video, fretboard, tab) and/or
/// the piano sheet music with its recording.
struct LessonView: View {
    let song: API.Song
    @State private var part: String

    init(song: API.Song) {
        self.song = song
        _part = State(initialValue: song.parts.first ?? "guitar")
    }

    var body: some View {
        VStack(spacing: 0) {
            if song.parts.count > 1 {
                Picker("Part", selection: $part) {
                    ForEach(song.parts, id: \.self) { Text($0.capitalized).tag($0) }
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)
                .padding(.bottom, 6)
            }
            let folder = Store.folder(for: song.id)
            LessonPage(file: folder.appendingPathComponent("\(part).html"), folder: folder)
                .id(part)
            // Newer piano pages have their own play bar and keyboard that light
            // up the notes; older ones get the plain player underneath.
            if part == "piano" && !LessonView.hasOwnPlayer(folder.appendingPathComponent("piano.html")) {
                AudioBar(file: folder.appendingPathComponent("piano.mp3"))
            }
        }
        .onAppear { try? AVAudioSession.sharedInstance().setCategory(.playback) }
        .navigationTitle(song.displayTitle)
        .navigationBarTitleDisplayMode(.inline)
    }
}

extension LessonView {
    static func hasOwnPlayer(_ page: URL) -> Bool {
        guard let text = try? String(contentsOf: page, encoding: .utf8) else { return false }
        return text.contains("id=\"earshot-player\"")
    }
}

/// The lesson page, opened straight from the phone's storage (works offline).
struct LessonPage: UIViewRepresentable {
    let file: URL
    let folder: URL

    func makeUIView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.allowsInlineMediaPlayback = true
        config.mediaTypesRequiringUserActionForPlayback = []
        let view = WKWebView(frame: .zero, configuration: config)
        view.isOpaque = false
        view.backgroundColor = .systemBackground
        view.loadFileURL(file, allowingReadAccessTo: folder)
        return view
    }

    func updateUIView(_ view: WKWebView, context: Context) {}
}

/// Play / pause and a position slider for the piano recording.
struct AudioBar: View {
    let file: URL
    @State private var player: AVAudioPlayer?
    @State private var playing = false
    @State private var position = 0.0
    private let tick = Timer.publish(every: 0.25, on: .main, in: .common).autoconnect()

    var body: some View {
        HStack {
            Button {
                guard let player else { return }
                if player.isPlaying { player.pause() } else { player.play() }
                playing = player.isPlaying
            } label: {
                Image(systemName: playing ? "pause.fill" : "play.fill").font(.title2)
            }
            Slider(value: $position, in: 0...max(player?.duration ?? 1, 1)) { editing in
                if !editing { player?.currentTime = position }
            }
        }
        .padding()
        .background(.bar)
        .onAppear {
            try? AVAudioSession.sharedInstance().setCategory(.playback)
            player = try? AVAudioPlayer(contentsOf: file)
        }
        .onDisappear { player?.stop() }
        .onReceive(tick) { _ in
            if let player, player.isPlaying { position = player.currentTime }
            playing = player?.isPlaying ?? false
        }
    }
}
