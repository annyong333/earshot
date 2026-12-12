import SwiftUI

struct ContentView: View {
    @EnvironmentObject var store: Store
    @State private var hasPasscode = !API.passcode.isEmpty
    @State private var path: [String] = []

    var body: some View {
        if !hasPasscode {
            SetupView { hasPasscode = true; AppDelegate.askForNotifications() }
        } else {
            NavigationStack(path: $path) {
                SongList()
                    .navigationTitle("Earshot")
                    .navigationDestination(for: String.self) { id in
                        if let song = store.songs.first(where: { $0.id == id }) {
                            LessonView(song: song)
                        }
                    }
            }
            .task { AppDelegate.askForNotifications(); store.startPolling() }
            .onChange(of: store.openSong) { _, id in
                guard let id else { return }
                store.openSong = nil
                if let song = store.songs.first(where: { $0.id == id }), store.isSaved(song) { path = [id] }
            }
        }
    }
}

struct SongList: View {
    @EnvironmentObject var store: Store

    var body: some View {
        List {
            Section { AddSong() }
            if let note = store.message {
                Section { Text(note).foregroundStyle(.red).font(.callout) }
            }
            Section {
                ForEach(store.songs) { song in
                    if store.isSaved(song) {
                        NavigationLink(value: song.id) { SongRow(song: song) }
                    } else {
                        SongRow(song: song)
                    }
                }
                .onDelete { rows in
                    let doomed = rows.map { store.songs[$0] }
                    Task { for song in doomed { await store.delete(song) } }
                }
            } header: {
                HStack {
                    Text("Songs")
                    Spacer()
                    PCStatus(lastSeen: store.workerLastSeen)
                }
            } footer: {
                if store.songs.isEmpty {
                    Text("Paste a YouTube link above. Your PC makes the lesson and this phone gets a notification when it's ready.")
                }
            }
        }
        .refreshable { await store.refresh() }
    }
}

struct AddSong: View {
    @EnvironmentObject var store: Store
    @State private var link = ""
    @State private var guitar = true
    @State private var piano = true
    @State private var sending = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                TextField("YouTube link", text: $link)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                Button("Paste") {
                    if let text = UIPasteboard.general.string { link = text }
                }
                .buttonStyle(.bordered)
            }
            HStack {
                Toggle("Guitar", isOn: $guitar).toggleStyle(.button)
                Toggle("Piano", isOn: $piano).toggleStyle(.button)
                Spacer()
                Button {
                    sending = true
                    Task {
                        let parts = (guitar ? ["guitar"] : []) + (piano ? ["piano"] : [])
                        if await store.add(url: link, parts: parts) { link = "" }
                        sending = false
                    }
                } label: {
                    if sending { ProgressView() } else { Text("Make lesson").bold() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(sending || !API.looksLikeYouTube(link) || !(guitar || piano))
            }
        }
        .padding(.vertical, 4)
        .onAppear {
            // a YouTube link copied from the YouTube app's Share > Copy link
            if link.isEmpty, UIPasteboard.general.hasURLs,
               let text = UIPasteboard.general.string, API.looksLikeYouTube(text) {
                link = text
            }
        }
    }
}

struct SongRow: View {
    @EnvironmentObject var store: Store
    let song: API.Song

    var body: some View {
        HStack(spacing: 12) {
            AsyncImage(url: URL(string: "https://i.ytimg.com/vi/\(song.videoId)/mqdefault.jpg")) { image in
                image.resizable().scaledToFill()
            } placeholder: { Color.secondary.opacity(0.2) }
            .frame(width: 64, height: 36)
            .clipShape(RoundedRectangle(cornerRadius: 4))

            VStack(alignment: .leading, spacing: 2) {
                Text(song.displayTitle).font(.headline).lineLimit(1)
                if let artist = song.artist, !artist.isEmpty {
                    Text(artist).font(.subheadline).foregroundStyle(.secondary).lineLimit(1)
                }
                status
            }
        }
    }

    @ViewBuilder var status: some View {
        let parts = song.parts.map(\.capitalized).joined(separator: " + ")
        if store.isSaved(song) {
            Text(parts).font(.caption).foregroundStyle(.secondary)
        } else if store.downloading.contains(song.id) {
            Label("Downloading…", systemImage: "arrow.down.circle").font(.caption).foregroundStyle(.blue)
        } else {
            switch song.status {
            case "queued":
                Label("Waiting for your PC", systemImage: "clock").font(.caption).foregroundStyle(.secondary)
            case "working":
                Label(song.step ?? "Working", systemImage: "gearshape.2").font(.caption).foregroundStyle(.orange)
            case "failed":
                HStack {
                    Text(song.error ?? "Failed").font(.caption).foregroundStyle(.red).lineLimit(2)
                    Button("Try again") { Task { await store.retry(song) } }.font(.caption).buttonStyle(.bordered)
                }
            default:
                if song.downloaded == true {
                    Text("Saved on another phone").font(.caption).foregroundStyle(.secondary)
                } else {
                    Button("Download") { Task { await store.download(song) } }.font(.caption).buttonStyle(.bordered)
                }
            }
        }
    }
}

/// When the PC last checked for work: if it's off or asleep, nothing gets made.
struct PCStatus: View {
    let lastSeen: Date?

    var body: some View {
        TimelineView(.periodic(from: .now, by: 30)) { context in
            let minutes = lastSeen.map { Int(context.date.timeIntervalSince($0) / 60) }
            if let minutes, minutes < 5 {
                Label("PC on", systemImage: "desktopcomputer").foregroundStyle(.green)
            } else if let minutes {
                Label("PC last seen \(minutes < 120 ? "\(minutes) min" : "\(minutes / 60) h") ago",
                      systemImage: "desktopcomputer").foregroundStyle(.orange)
            } else {
                Label("PC not seen yet", systemImage: "desktopcomputer").foregroundStyle(.secondary)
            }
        }
        .font(.caption)
        .textCase(nil)
    }
}

struct SetupView: View {
    var done: () -> Void
    @State private var code = ""
    @State private var checking = false
    @State private var problem: String?

    var body: some View {
        VStack(spacing: 20) {
            Image(systemName: "ear.and.waveform").font(.system(size: 64)).foregroundStyle(.tint)
            Text("Earshot").font(.largeTitle.bold())
            Text("Enter the passcode for your Earshot server.")
                .multilineTextAlignment(.center).foregroundStyle(.secondary)
            SecureField("Passcode", text: $code)
                .textFieldStyle(.roundedBorder)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
            if let problem { Text(problem).foregroundStyle(.red).font(.callout) }
            Button {
                checking = true
                Task {
                    Keychain.write("passcode", code.trimmingCharacters(in: .whitespacesAndNewlines))
                    do { _ = try await API.songs(); done() } catch {
                        problem = error.localizedDescription
                        Keychain.write("passcode", "")
                    }
                    checking = false
                }
            } label: {
                if checking { ProgressView() } else { Text("Continue").bold().frame(maxWidth: .infinity) }
            }
            .buttonStyle(.borderedProminent)
            .disabled(code.isEmpty || checking)
        }
        .padding(32)
    }
}
