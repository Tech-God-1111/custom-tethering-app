# Yamaha PSR-I500 Companion

A separate local companion application. The existing Nikon camera application remains unchanged.

## Included
- Flask dashboard and USB-MIDI input discovery.
- Incoming MIDI event monitor with active-note display.
- Song request workspace (local capture only; no AI response is fabricated).
- Manual PSR-I500 performance profile for style, tempo, transpose, time signature, ACMP and Sync Start.
- Explicit custom AI training boundary. AI is not connected yet.

## Hardware truth boundary
USB-MIDI input can expose messages the keyboard actually sends, such as note-on/note-off. It does not guarantee that every PSR-I500 panel setting is readable. The app does not claim to detect style, tempo, transpose, ACMP or Sync Start from MIDI. Enter and confirm those values manually. The app never sends MIDI or changes keyboard settings.

## Windows / PowerShell
From the repository root:

```powershell
py -3 -m venv .venv-keyboard
.\.venv-keyboard\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r keyboard\requirements.txt
python keyboard_app.py
```

Open http://127.0.0.1:5051. Connect the PSR-I500 through USB TO HOST, select its input port, then click CONNECT MIDI.

## API
- GET /api/status
- GET /api/midi/ports
- POST /api/midi/connect with { "port": "exact input port name" }
- POST /api/midi/disconnect
- GET /api/midi/events
- POST /api/song/request (stores a local request; no AI call)
- GET /api/song/request/latest
- GET/POST /api/performance-profile

The future assistant should receive song identity, difficulty, playing-hand constraint, manually confirmed keyboard profile and MIDI observations clearly labelled as observations. Never commit API keys, Colab credentials or private model weights.
