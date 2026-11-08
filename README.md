# Nikon AI Camera — Custom Tethering App

A local web-based tethering dashboard and photography assistant for the **Nikon D5200**. The camera's HDMI output is captured by a computer, displayed in a browser, and optionally analysed by an AI assistant using a fresh camera frame and settings that the photographer has manually scanned and confirmed.

> **Important:** This application provides photography advice only. It does not remotely control the Nikon D5200 or change camera settings.

## Contents
- [Features](#features)
- [Architecture and workflow](#architecture-and-workflow)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Hardware setup](#hardware-setup)
- [Installation](#installation)
- [Configuration](#configuration)
- [Launch](#launch)
- [Using the dashboard](#using-the-dashboard)
- [Manual OCR system](#manual-ocr-system)
- [AI assistant](#ai-assistant)
- [Local knowledge base](#local-knowledge-base)
- [API reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Security](#security)
- [Limitations and future work](#limitations-and-future-work)

## Features

### Nikon D5200 HDMI tethering
- Live camera feed through a compatible HDMI capture device.
- Browser-based dashboard served by Flask.
- Camera start/stop controls and connection status.
- One shared OpenCV camera manager and capture device.
- Live resolution information, fullscreen view, rule-of-thirds overlay, theme toggle, and frame snapshot control.

### Manual one-shot OCR
RapidOCR reads five fields from the Nikon shooting-information display:
- Shooting mode
- Shutter speed
- Aperture
- ISO
- Exposure compensation

OCR is deliberately user-triggered. The live video feed does not cause OCR to run. The photographer reviews the detected values and explicitly confirms a scan before those values can be used as current settings by the AI. Unreadable values remain unavailable rather than being guessed.

### AI photography assistant
- NVIDIA NIM integration.
- Mistral Large 4 primary model by default.
- Configurable Nemotron fallback model.
- Fresh camera frame can be included with a question.
- Only user-confirmed camera settings are included.
- Optional local photography reference notes.
- AI recommendations are advisory; no camera controls are exposed.

## Architecture and workflow

The application has a browser frontend and a Python/Flask backend.

1. Nikon D5200 HDMI output connects to an HDMI capture device.
2. The capture device connects to the Windows computer.
3. OpenCV reads the capture device through the configured DirectShow backend.
4. A single shared CameraManager supplies frames to the live stream and backend operations.
5. The photographer selects **READ CAMERA SETTINGS**.
6. The backend obtains one frame from the shared camera manager and invokes RapidOCR once.
7. Candidate values appear in the dashboard for review.
8. The photographer selects **CONFIRM SETTINGS** to approve the latest scan.
9. An AI question uses a fresh frame and the confirmed settings, if available. It does not trigger OCR.
10. The AI coordinator adds relevant local notes and sends the request to NVIDIA NIM.

### OCR state flow

~~~text
waiting → scanning → review → confirmed
                    ↘ failed
~~~

Starting a new scan clears the previous candidate and confirmation. Only the latest scan ID can be confirmed.

**Live video and OCR are independent.** Streaming video does not mean the application is continuously reading camera settings.

## Project structure

~~~text
custom-tethering-app/
├── README.md
├── backend/
│   ├── app.py
│   ├── camera.py
│   ├── config.py
│   ├── metadata_reader.py
│   ├── metadata_store.py
│   ├── ai_client.py
│   ├── ai_coordinator.py
│   ├── knowledge_base.py
│   └── requirements.txt
└── frontend/
    ├── index.html
    ├── css/
    │   └── style.css
    └── js/
        └── app.js
~~~

### Backend modules

| File | Responsibility |
|---|---|
| backend/app.py | Flask app, dashboard routes, camera controls, manual OCR endpoints, AI endpoint, and MJPEG stream |
| backend/camera.py | Shared OpenCV capture device and latest-frame access |
| backend/config.py | Camera, Flask, and NVIDIA configuration; loads environment variables |
| backend/metadata_reader.py | One-shot RapidOCR and parsing of Nikon camera settings |
| backend/metadata_store.py | Thread-safe scan state, scan IDs, confirmation, and reset |
| backend/ai_client.py | NVIDIA NIM requests, image encoding, response handling, and fallback |
| backend/ai_coordinator.py | Builds AI context from the question, confirmed settings, frame, and local notes |
| backend/knowledge_base.py | Loads and selects local Markdown/text reference material |

## Requirements

- Windows 10 or Windows 11 is the intended capture environment.
- Python 3.10 or newer.
- Nikon D5200 with HDMI output.
- Compatible HDMI capture device.
- Modern browser (Chrome, Edge, or Firefox).
- NVIDIA NIM API key with access to the configured model.
- Internet access for NVIDIA NIM requests.

Python packages are listed in **backend/requirements.txt**:
- Flask
- OpenCV
- NumPy
- RapidOCR ONNX Runtime
- Requests
- python-dotenv

## Hardware setup

~~~text
Nikon D5200 HDMI output
        |
        v
HDMI capture device
        | USB
        v
Windows computer
        |
        +-- OpenCV camera capture
        +-- Flask backend
        +-- Browser dashboard
~~~

1. Connect the Nikon D5200 HDMI output to the capture device.
2. Connect the capture device to the computer.
3. Power on the camera and select the desired camera display.
4. For OCR, show the Nikon shooting-information display clearly in the HDMI feed.
5. Close other programs that may be using the capture device before launching the application.

The current capture configuration is device index **1**, requested resolution **1280 × 720**, and Windows **DirectShow (DSHOW)**. These values intentionally preserve the existing hardware setup.

## Installation

Open PowerShell in the project directory.

### 1. Clone the repository

~~~powershell
git clone https://github.com/Tech-God-1111/custom-tethering-app.git
cd custom-tethering-app
~~~

If the project is already on your computer, open that existing directory instead.

### 2. Create and activate a virtual environment

~~~powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

If PowerShell blocks activation, use the environment's Python executable directly:

~~~powershell
.\.venv\Scripts\python.exe --version
~~~

### 3. Install dependencies

~~~powershell
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
~~~

Activate the intended virtual environment before installing packages. If you use an existing environment outside the project folder, run its Python executable explicitly.

## Configuration

Create **backend/.env**. This file is local configuration and must not be committed to GitHub.

Example:

~~~dotenv
# Required: use your own NVIDIA NIM API key
NVIDIA_API_KEY=your_nvidia_api_key_here

# NVIDIA NIM endpoint
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1

# Primary model
NVIDIA_MODEL=mistralai/mistral-large-4-1t-a52b

# Optional fallback model; leave empty to disable
NVIDIA_FALLBACK_MODEL=nvidia/nemotron-3-nano-omni-30b-a3b-reasoning

# Request and reasoning settings
NVIDIA_TIMEOUT_SECONDS=150
NVIDIA_REASONING_EFFORT=medium
NVIDIA_NEMOTRON_THINKING=false
NVIDIA_FALLBACK_MAX_TOKENS=8192
NVIDIA_FALLBACK_REASONING_BUDGET=4096

# Local Flask server
FLASK_HOST=127.0.0.1
FLASK_PORT=5000
FLASK_DEBUG=false
~~~

### Configuration notes
- Replace the example API key with your own NVIDIA key.
- Never hardcode a real API key in Python files, commit it, or share it in screenshots or public messages.
- The default primary model is **mistralai/mistral-large-4-1t-a52b**.
- The default fallback is **nvidia/nemotron-3-nano-omni-30b-a3b-reasoning**.
- Set NVIDIA_FALLBACK_MODEL to an empty value to disable fallback.
- Both models use the same NVIDIA API key.
- The selected model must be available to your NVIDIA account; model availability and provider limits can change.
- FLASK_HOST defaults to 127.0.0.1 so the server is local to the computer.
- Do not enable Flask debug mode for a network-accessible deployment.

## Launch

From the project root, activate the virtual environment and run:

~~~powershell
cd backend
python app.py
~~~

Alternatively, from the project root:

~~~powershell
.\.venv\Scripts\python.exe .\backend\app.py
~~~

The application attempts to start the configured camera during launch. If the capture device is unavailable, the dashboard can still load and the camera can be started from the interface after correcting the connection.

Open the dashboard:

**http://127.0.0.1:5000**

AI status:

**http://127.0.0.1:5000/api/ai/status**

Stop the server with **Ctrl+C** in the PowerShell window.

## Using the dashboard

1. Connect and power on the Nikon D5200 and HDMI capture device.
2. Launch the Python application.
3. Open the dashboard in your browser.
4. Confirm that the live view is receiving the camera feed.
5. Use the camera controls to start or stop the feed.
6. Display the camera's shooting-information screen.
7. Run a manual settings scan and review the values.
8. Confirm the scan if the values are correct.
9. Enter a photography question in the AI assistant.

The AI can receive a fresh frame even when no settings have been confirmed. In that case, current camera settings are treated as unavailable.

## Manual OCR system

OCR is user-triggered and single-frame.

### Read
1. Display the Nikon D5200 shooting-information screen in the HDMI feed.
2. Click **READ CAMERA SETTINGS**.
3. The backend obtains one frame using the shared CameraManager.
4. RapidOCR is initialized lazily on the first scan, if needed.
5. RapidOCR is invoked once for that scan.
6. The dashboard displays candidate values and detection states.

### Review and confirm
- Compare every detected value with the camera display.
- Click **CONFIRM SETTINGS** only when the readings are acceptable.
- Confirmation applies to the latest scan ID.
- Confirmed values can then be included in later AI requests.

### Read again or reset
- **READ AGAIN** performs a new scan and invalidates the previous confirmation.
- The reset control clears candidate and confirmed values.
- An unreadable field remains **NOT DETECTED**. The AI is instructed not to infer it.

### Important implementation guarantees
- GET /api/camera/metadata returns cached state only; it never runs OCR.
- POST /api/camera/metadata/scan performs one scan operation.
- OCR receives a frame from camera.get_frame(); it does not open another VideoCapture.
- There is no background metadata-monitor thread or automatic OCR polling.
- AI requests do not trigger OCR.
- Only confirmed metadata is passed to the AI coordinator.
- A new scan invalidates the previous candidate and confirmation.

## AI assistant

The assistant is intended to help with photography decisions, not to operate the camera.

For each AI question, the backend:
- Validates the question.
- Reads confirmed metadata from the backend metadata store.
- Obtains a fresh frame from the shared camera manager, if available.
- Encodes the frame as JPEG.
- Adds relevant local reference notes, if available.
- Sends the request to NVIDIA NIM.

### Models and fallback

Default primary model:

**mistralai/mistral-large-4-1t-a52b**

Default fallback model:

**nvidia/nemotron-3-nano-omni-30b-a3b-reasoning**

The client can retry with the fallback for eligible provider errors. Authentication failures (HTTP 401/403) are not retried because the same credentials would fail with the fallback too. If a model rejects image input, the client can retry that model without the image and report that image analysis was not performed.

### AI context rules

The assistant is instructed to:
- Treat only user-confirmed OCR readings as current settings.
- Treat missing or unreadable fields as unknown.
- Avoid inventing details not visible in the supplied camera frame.
- Distinguish general photography advice from verified D5200-specific facts.
- Give recommendations only and never claim to have changed camera settings.

**Qwen LoRA V2 is not bundled or integrated in this repository version.** The current cloud AI path is NVIDIA NIM.

## Local knowledge base

The backend can load local reference documents from **backend/knowledge/**. Create this folder if it does not exist, then add your own photography notes.

Supported formats:
- .txt
- .md

Current retrieval behavior:
- Loads up to 50 documents.
- Skips individual files larger than 256 KB.
- Selects relevant paragraphs using keyword matching.
- Limits reference context to approximately 3,500 characters by default.
- Continues to operate if the directory is missing or empty.

This is a lightweight local reference retriever, not a vector database. Use reliable notes, especially for Nikon D5200-specific information. Relevant excerpts may be included in requests sent to NVIDIA NIM.

## API reference

All endpoints are served by the Flask application.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Serves the dashboard |
| GET | /api/camera/status | Returns camera connection and frame status |
| POST | /api/camera/start | Starts the shared camera manager |
| POST | /api/camera/stop | Stops the camera manager |
| GET | /api/camera/metadata | Returns cached OCR/confirmation state only |
| POST | /api/camera/metadata/scan | Gets one shared-camera frame and performs one OCR pass |
| POST | /api/camera/metadata/confirm | Confirms the latest scan using its scan ID |
| POST | /api/camera/metadata/reset | Clears scan and confirmation state |
| GET | /api/ai/status | Returns AI coordinator and model configuration status |
| POST | /api/ai/ask | Sends a question, fresh frame, and confirmed metadata to the AI |
| GET | /video_feed | Streams the camera feed as MJPEG |

### Confirm request example

POST /api/camera/metadata/confirm

~~~json
{
  "scan_id": "scan-id-returned-by-the-latest-scan"
}
~~~

The scan ID must match the latest successful scan. An old scan ID is rejected.

### AI question example

POST /api/ai/ask

~~~json
{
  "question": "What would you recommend for a moving subject in this lighting?"
}
~~~

The browser does not provide trusted camera metadata. The backend reads confirmed settings directly from its own metadata store.

## Camera configuration

The current values are defined in **backend/config.py**:

| Setting | Value |
|---|---|
| Camera | Nikon D5200 |
| OpenCV device index | 1 |
| Requested width | 1280 |
| Requested height | 720 |
| Capture backend | DSHOW (Windows DirectShow) |

These values intentionally match the existing hardware configuration. If the capture device changes, update the configuration deliberately and verify the correct device index.

The camera manager owns one OpenCV VideoCapture instance. Its capture loop updates the latest frame, and other components obtain a copy through get_frame().

## Troubleshooting

### Camera disconnected or live view blank
1. Confirm the camera is powered on and HDMI output is connected.
2. Confirm the capture device is connected to the computer.
3. Close OBS, Windows Camera, video-call applications, or other programs that may have locked the capture device.
4. Check that the capture device is still available at OpenCV index 1.
5. Confirm the capture device supports the requested resolution.
6. Restart the application after changing the hardware connection.

### Camera opens but no frame arrives
- Wait for the capture device to initialize.
- Check the HDMI cable and camera display output.
- Reconnect the capture device and restart the application.
- Review the PowerShell log for camera initialization errors.

### OCR does not detect a setting
- Ensure the Nikon shooting-information display is visible in the HDMI feed.
- Make sure the display is sharp, large enough, and unobscured.
- Try another manual scan.
- Check detected values against the camera before confirming.
- Missing values are intentionally left unknown rather than guessed.

### OCR engine fails to initialize
From the project root, reinstall the dependencies:

~~~powershell
python -m pip install -r backend\requirements.txt
~~~

Restart the application. RapidOCR is initialized lazily when the first manual scan is requested.

### NVIDIA API key is missing
- Confirm backend/.env exists.
- Confirm it contains NVIDIA_API_KEY with your own key.
- Restart Flask after editing the file.
- Do not add quotation marks unless they are part of the actual key.

### NVIDIA request fails
- Check internet connectivity.
- Confirm the API key is valid and has access to the selected model.
- Verify the model ID and NVIDIA NIM availability.
- Check the backend terminal for provider errors.
- Confirm that the fallback model is also available if fallback is enabled.

### Dashboard loads but AI is unavailable
Open **/api/ai/status** and inspect the response. Check the backend terminal and verify the .env configuration.

### Port 5000 is already in use
Set another port in backend/.env:

~~~dotenv
FLASK_PORT=5001
~~~

Restart the application and open **http://127.0.0.1:5001**.

## Security

- Keep backend/.env private. It contains the NVIDIA API key.
- Never commit API keys, tokens, or other secrets.
- The default Flask host is 127.0.0.1, limiting access to the local computer.
- Do not expose the development Flask server directly to the public internet.
- Questions and camera frames may be sent to the configured NVIDIA NIM endpoint for AI processing.
- Confirmed settings may be included in AI requests; unconfirmed OCR candidates are not.
- Selected excerpts from local knowledge documents may be included in AI requests.
- The application does not provide remote shutter release or camera setting control.

## Limitations and future work

### Current limitations
- Designed around the Nikon D5200 HDMI capture workflow.
- Camera capture uses the configured Windows DirectShow device index.
- OCR reads the shooting-information display and should be checked against the camera.
- OCR is manual and single-frame, not continuous.
- AI responses depend on NVIDIA NIM availability, model access, network connectivity, and API limits.
- Local reference retrieval uses keyword matching rather than semantic/vector search.
- Qwen LoRA V2 is not integrated in this repository version.
- The application provides advice only and does not control the camera.

### Possible future improvements
- Integrate and evaluate the separately trained Qwen LoRA V2 adapter.
- Expand and validate the Nikon D5200 reference library.
- Add automated tests for camera-independent API and metadata-state behavior.
- Improve OCR parsing with more real camera-display samples.
- Add optional session history and export features.

## License

No license is declared in this repository at the time this README was written. Unless a license is added, default copyright rules apply; do not assume that the code is licensed for reuse or redistribution.
