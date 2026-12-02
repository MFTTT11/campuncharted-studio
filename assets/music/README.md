# CampUncharted Custom Music Beds (`assets/music/`)

Drop royalty-free background music tracks (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`, `.aac`) into this folder to automatically replace the built-in procedural sub-bass/string pad while keeping nature ambience, beat-synced whoosh SFX, sidechain ducking, and `-14 LUFS` mastering.

## Optional Organization

- **Flat files:** Any audio file placed directly in `assets/music/` is automatically discovered, seamlessly looped to match the narration duration, and rotated across videos.
- **Format folders (optional):** Place Short-specific tracks in `assets/music/shorts/` and Documentary tracks in `assets/music/documentary/`.
- **Mood keywords (optional):** Include mood keywords in filenames or subfolders (`alpine`, `forest`, `rain`, `campfire`, `night`, `canyon`, `epic`, `cinematic`) so CampUncharted automatically matches the track to each topic's mood.
- **Zero-setup default:** If this folder contains no audio tracks, CampUncharted automatically synthesizes a deep cinematic sub-bass + bowed-string ensemble + stereo nature soundscape.
