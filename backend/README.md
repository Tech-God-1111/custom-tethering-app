# Nikon AI Camera — backend

## Run (Windows PowerShell)

```powershell
cd Nikon_AI_Camera\backend
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
python app.py
```

Open `http://127.0.0.1:5000`.

## OCR contract

* OCR runs only when `READ CAMERA SETTINGS` / `READ AGAIN` is clicked.
* One click = one frame from the shared `CameraManager` + one RapidOCR pass.
* `GET /api/camera/metadata` returns cached state and never runs OCR.
* `CONFIRM SETTINGS` accepts only the latest scan ID.
* A new scan immediately invalidates the previous confirmation.
* The AI receives confirmed metadata only; unreadable fields are `NOT DETECTED`.

## Model fallback

`NVIDIA_MODEL` is the primary model (Mistral Large). If that request fails for
any reason other than an authentication error, the backend retries it once with
`NVIDIA_FALLBACK_MODEL` (Nemotron 3 Nano Omni by default). The same API key is
used. Fallback answers report which model answered, and the camera frame is
kept when the fallback model accepts images. `NVIDIA_FALLBACK_MAX_TOKENS` and
`NVIDIA_FALLBACK_REASONING_BUDGET` tune the reasoning payload. Set
`NVIDIA_FALLBACK_MODEL=` in `backend/.env` to disable the fallback.

## Tests (no camera required)

```powershell
cd Nikon_AI_Camera\backend
python -m unittest discover -s tests -v
```

Local `.md` / `.txt` photography notes may be added to `backend/knowledge/`.
The knowledge base can be empty.
