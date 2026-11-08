"""Central configuration for the Nikon AI Camera backend.

Secrets are read from ``backend/.env`` (see ``.env.example``).  The camera
settings are intentionally fixed to the hardware configuration used by this
project and are not overridable from the environment.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ==========================================
# PATHS
# ==========================================

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
KNOWLEDGE_DIR = BACKEND_DIR / "knowledge"
ENV_FILE = BACKEND_DIR / ".env"

# Load backend/.env without overwriting variables already set by the shell.
load_dotenv(ENV_FILE, override=False)

# ==========================================
# CAMERA (fixed for the Nikon D5200 HDMI setup)
# ==========================================

CAMERA_NAME = "Nikon D5200"
CAMERA_INDEX = 1
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_BACKEND = "DSHOW"

# ==========================================
# FLASK
# ==========================================

HOST = os.getenv("FLASK_HOST", "127.0.0.1").strip() or "127.0.0.1"
PORT = int(os.getenv("FLASK_PORT", "5000"))
DEBUG = os.getenv("FLASK_DEBUG", "false").strip().lower() in {"1", "true", "yes"}

# ==========================================
# NVIDIA NIM
# ==========================================

# Never hardcode a real key here.  The client validates this at request time.
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
NVIDIA_BASE_URL = os.getenv(
    "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
).strip()
NVIDIA_MODEL = os.getenv(
    "NVIDIA_MODEL", "mistralai/mistral-large-4-1t-a52b"
).strip()

# Automatic fallback.  The same API key is used.  Set NVIDIA_FALLBACK_MODEL
# to an empty value to disable the fallback.
NVIDIA_FALLBACK_MODEL = os.getenv(
    "NVIDIA_FALLBACK_MODEL",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
).strip()
NVIDIA_FALLBACK_MAX_TOKENS = int(
    os.getenv("NVIDIA_FALLBACK_MAX_TOKENS", "8192")
)
NVIDIA_FALLBACK_REASONING_BUDGET = int(
    os.getenv("NVIDIA_FALLBACK_REASONING_BUDGET", "4096")
)

NVIDIA_TIMEOUT_SECONDS = int(os.getenv("NVIDIA_TIMEOUT_SECONDS", "150"))
NVIDIA_REASONING_EFFORT = os.getenv(
    "NVIDIA_REASONING_EFFORT", "medium"
).strip().lower()
NVIDIA_NEMOTRON_THINKING = os.getenv(
    "NVIDIA_NEMOTRON_THINKING", "false"
).strip().lower() in {"1", "true", "yes"}

# Qwen LoRA V2 is not bundled with this delivery and is not loaded.
LOCAL_QWEN_V2_STATUS = "pending - LoRA is not bundled or integrated"
