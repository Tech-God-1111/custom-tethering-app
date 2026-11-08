/* =========================================================
   NIKON AI CAMERA — frontend logic (v0.4)
   Manual one-shot OCR only:
     POST /api/camera/metadata/scan     (one click = one OCR pass)
     POST /api/camera/metadata/confirm  (latest scan ID only)
     POST /api/camera/metadata/reset
     GET  /api/camera/metadata          (cached state, never OCR)
   There is no OCR polling anywhere in this file.
   ========================================================= */

const $ = (id) => document.getElementById(id);

const cameraFeed = $("cameraFeed");
const placeholder = $("placeholder");
const videoBox = $("videoBox");

const startBtn = $("startBtn");
const stopBtn = $("stopBtn");
const snapBtn = $("snapBtn");

const headerDot = $("headerDot");
const headerStatus = $("headerStatus");
const liveLabel = $("liveLabel");

const connectionInfo = $("connectionInfo");
const resolutionInfo = $("resolutionInfo");
const resolutionLabel = $("resolutionLabel");
const videoStatus = $("videoStatus");
const backendStatus = $("backendStatus");

const aiStatusDot = $("aiStatusDot");
const aiStatusText = $("aiStatusText");
const aiProcessorStatus = $("aiProcessorStatus");
const aiModelName = $("aiModelName");
const aiContext = $("aiContext");
const aiContextDot = $("aiContextDot");
const aiContextText = $("aiContextText");

const metadataPanel = $("metadataPanel");
const ocrStatusDot = $("ocrStatusDot");
const ocrStatusText = $("ocrStatusText");
const ocrAge = $("ocrAge");
const ocrNote = $("ocrNote");

const scanBtn = $("scanBtn");
const readAgainBtn = $("readAgainBtn");
const confirmBtn = $("confirmBtn");
const resetBtn = $("resetBtn");

const chat = $("chat");
const aiQuestion = $("aiQuestion");
const askAiBtn = $("askAiBtn");
const aiLoading = $("aiLoading");
const charCount = $("charCount");

const metadataFields = {
    mode: ["metaMode", "metaModeState"],
    shutter_speed: ["metaShutter", "metaShutterState"],
    aperture: ["metaAperture", "metaApertureState"],
    iso: ["metaISO", "metaISOState"],
    exposure_compensation: ["metaExposure", "metaExposureState"]
};

const OCR_STATUS_TEXT = {
    waiting: "WAITING FOR MANUAL SCAN",
    scanning: "SCANNING",
    review: "REVIEW DETECTED VALUES",
    confirmed: "SETTINGS CONFIRMED",
    failed: "SCAN FAILED"
};

const EMPTY_VALUES = () => ({
    mode: null,
    shutter_speed: null,
    aperture: null,
    iso: null,
    exposure_compensation: null
});

let cameraRunning = false;
let requestInProgress = false;
let scanInProgress = false;
let confirmInProgress = false;
let aiRequestInProgress = false;
let aiReady = false;

let metadataState = {
    status: "waiting",
    scan_id: null,
    values: EMPTY_VALUES(),
    field_confidence: {},
    confirmed: false,
    confirmed_values: null,
    error: null,
    updated_at: null
};


// ------------------------------------------
// SMALL UI HELPERS
// ------------------------------------------

function toast(message, type = "info") {
    const el = document.createElement("div");
    el.className = "toast" + (type === "error" ? " error" : "");
    el.textContent = message;
    $("toasts").appendChild(el);

    setTimeout(() => {
        el.classList.add("out");
        el.addEventListener("animationend", () => el.remove(), { once: true });
    }, 4200);
}

function shutterFlash() {
    const f = $("flash");
    f.classList.remove("go");
    void f.offsetWidth;
    f.classList.add("go");
}

function scrollChat() {
    chat.scrollTo({ top: chat.scrollHeight, behavior: "smooth" });
}

function addMessage(role, text) {
    const msg = document.createElement("div");
    msg.className = "msg " + role;

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = role === "user" ? "YOU" : "AI";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;

    msg.append(avatar, bubble);
    chat.appendChild(msg);
    scrollChat();
    return bubble;
}

// Typewriter reveal for AI answers. This is display only, not OCR polling.
function typeInto(bubble, text) {
    return new Promise((resolve) => {
        const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

        if (reduce || text.length > 1800) {
            bubble.textContent = text;
            return resolve();
        }

        bubble.classList.add("caret");
        bubble.textContent = "";

        let i = 0;
        const step = Math.max(2, Math.ceil(text.length / 260));

        const timer = setInterval(() => {
            i += step;
            bubble.textContent = text.slice(0, i);
            scrollChat();

            if (i >= text.length) {
                clearInterval(timer);
                bubble.textContent = text;
                bubble.classList.remove("caret");
                resolve();
            }
        }, 16);
    });
}

async function requestJson(url, options = {}) {
    const response = await fetch(url, options);

    let data = null;
    try {
        data = await response.json();
    } catch (_) {
        data = null;
    }

    if (!response.ok || (data && data.success === false)) {
        const message =
            (data && (data.error || data.message)) ||
            `Request failed (HTTP ${response.status}).`;
        const error = new Error(message);
        error.status = response.status;
        error.data = data;
        error.detail = data ? data.details : null;
        throw error;
    }

    return data;
}


// ------------------------------------------
// CAMERA INTERFACE
// ------------------------------------------

function updateInterface(connected, resolution = "--", running = connected) {
    const wasConnected = cameraFeed.dataset.connected === "true";
    cameraRunning = Boolean(running);
    cameraFeed.dataset.connected = String(Boolean(connected));

    headerDot.classList.toggle("connected", connected);
    headerStatus.textContent = connected ? "CONNECTED" : (running ? "STARTING" : "DISCONNECTED");

    const label = liveLabel.querySelector("b");
    label.textContent = connected ? "LIVE" : (running ? "STARTING" : "OFFLINE");
    liveLabel.classList.toggle("active", connected);
    videoBox.classList.toggle("live", connected);

    connectionInfo.textContent = connected ? "Connected" : (running ? "Starting" : "Disconnected");
    resolutionInfo.textContent = connected ? resolution : "--";
    resolutionLabel.textContent = connected ? resolution : "NO SIGNAL";

    videoStatus.textContent = connected ? "RECEIVING" : (running ? "STARTING" : "WAITING");
    videoStatus.classList.toggle("online", connected);

    startBtn.disabled = running || requestInProgress;
    stopBtn.disabled = !running || requestInProgress;
    snapBtn.disabled = !connected;

    if (!connected) {
        cameraFeed.style.display = "none";
        cameraFeed.removeAttribute("src");
        placeholder.style.display = "flex";
    } else if (cameraFeed.getAttribute("src") !== "/video_feed") {
        cameraFeed.src = "/video_feed";
        cameraFeed.style.display = "block";
        placeholder.style.display = "none";
    }

    syncMetadataControls();

    if (connected && !wasConnected) shutterFlash();
}

function syncMetadataControls() {
    const busy = scanInProgress || confirmInProgress || requestInProgress;
    const hasReading =
        metadataState.status === "review" || metadataState.status === "confirmed";

    scanBtn.hidden = hasReading;
    readAgainBtn.hidden = !hasReading;

    scanBtn.disabled = !cameraRunning || busy;
    readAgainBtn.disabled = !cameraRunning || busy;
    confirmBtn.disabled = metadataState.status !== "review" || busy;
    resetBtn.disabled = (metadataState.status === "waiting" && !metadataState.scan_id) || busy;
}

function setBackend(online) {
    backendStatus.textContent = online ? "ONLINE" : "OFFLINE";
    backendStatus.classList.toggle("online", online);
    backendStatus.classList.toggle("offline", !online);
}


// ------------------------------------------
// CAMERA STATUS (not OCR)
// ------------------------------------------

async function refreshStatus() {
    try {
        const data = await requestJson("/api/camera/status");
        setBackend(true);
        updateInterface(
            Boolean(data.connected),
            data.resolution || "--",
            Boolean(data.running)
        );
    } catch (error) {
        console.error("Camera status error:", error);
        setBackend(false);
        updateInterface(false, "--", false);
    }
}


// ------------------------------------------
// START / STOP CAMERA
// ------------------------------------------

startBtn.addEventListener("click", async () => {
    if (requestInProgress) return;

    requestInProgress = true;
    startBtn.disabled = true;
    syncMetadataControls();

    try {
        await requestJson("/api/camera/start", { method: "POST" });
        await refreshStatus();
        toast("Camera started.");
    } catch (error) {
        toast(error.message, "error");
        console.error(error);
    } finally {
        requestInProgress = false;
        await refreshStatus();
    }
});

stopBtn.addEventListener("click", async () => {
    if (requestInProgress) return;

    requestInProgress = true;
    stopBtn.disabled = true;
    syncMetadataControls();

    try {
        await requestJson("/api/camera/stop", { method: "POST" });
        updateInterface(false, "--", false);
        toast("Camera stopped.");
    } catch (error) {
        toast(error.message, "error");
        console.error(error);
    } finally {
        requestInProgress = false;
        await refreshStatus();
    }
});


// ------------------------------------------
// VIEWER TOOLS: grid, snapshot, fullscreen
// ------------------------------------------

$("gridBtn").addEventListener("click", (e) => {
    const on = $("thirds").classList.toggle("on");
    e.currentTarget.setAttribute("aria-pressed", String(on));
});

snapBtn.addEventListener("click", () => {
    try {
        const w = cameraFeed.naturalWidth;
        const h = cameraFeed.naturalHeight;

        if (!cameraRunning || !w || !h) throw new Error("No frame available yet.");

        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        canvas.getContext("2d").drawImage(cameraFeed, 0, 0, w, h);

        const link = document.createElement("a");
        const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
        link.download = `nikon-frame-${stamp}.png`;
        link.href = canvas.toDataURL("image/png");
        link.click();

        shutterFlash();
        toast("Frame saved to your downloads.");
    } catch (error) {
        toast("Could not save frame: " + error.message, "error");
    }
});

$("fsBtn").addEventListener("click", () => {
    if (document.fullscreenElement) {
        document.exitFullscreen();
    } else if (videoBox.requestFullscreen) {
        videoBox.requestFullscreen().catch(() => toast("Fullscreen is not available.", "error"));
    }
});


// ------------------------------------------
// MANUAL ONE-SHOT OCR METADATA
// ------------------------------------------

function setAIContext(confirmed) {
    aiContext.dataset.state = confirmed ? "confirmed" : "unconfirmed";
    aiContextDot.classList.toggle("connected", confirmed);
    aiContextText.textContent = confirmed
        ? "SETTINGS CONFIRMED · AI WILL USE THEM"
        : "NO CONFIRMED SETTINGS · AI WILL NOT ASSUME";
}

function setStatusDot(state) {
    ocrStatusDot.classList.remove("connected", "scanning", "failed");
    if (state === "confirmed") ocrStatusDot.classList.add("connected");
    if (state === "review" || state === "scanning") ocrStatusDot.classList.add("scanning");
    if (state === "failed") ocrStatusDot.classList.add("failed");
}

function fieldState(status, value, confidence) {
    if (value == null) {
        if (status === "scanning") return ["SCANNING", "scanning"];
        if (status === "failed") return ["SCAN FAILED", "failed"];
        if (status === "waiting") return ["AWAITING SCAN", "awaiting"];
        return ["NOT DETECTED", "missing"];
    }

    if (status === "confirmed") return ["CONFIRMED", "confirmed"];

    const score = typeof confidence === "number" ? confidence : null;
    if (score == null) return ["DETECTED · CHECK", "detected"];

    const pct = Math.round(score * 100);
    if (score < 0.70) return [`${pct}% OCR · CHECK`, "low"];
    return [`${pct}% OCR`, "detected"];
}

function renderMetadata(data) {
    const status = OCR_STATUS_TEXT[data.status] ? data.status : "waiting";
    metadataState = {
        status,
        scan_id: data.scan_id || null,
        values: data.values || EMPTY_VALUES(),
        field_confidence: data.field_confidence || {},
        confirmed: Boolean(data.confirmed),
        confirmed_values: data.confirmed_values || null,
        error: data.error || null,
        updated_at: data.updated_at || null
    };

    metadataPanel.dataset.state = status;
    ocrStatusText.textContent = OCR_STATUS_TEXT[status];
    ocrAge.textContent =
        status === "confirmed" ? "CONFIRMED" :
        status === "review" ? "SINGLE FRAME" :
        status === "scanning" ? "READING" :
        status === "failed" ? "NO DATA" : "--";

    setStatusDot(status);

    const values = data.confirmed && data.confirmed_values
        ? data.confirmed_values
        : (data.values || EMPTY_VALUES());

    for (const [field, ids] of Object.entries(metadataFields)) {
        const [valueId, stateId] = ids;
        const valueEl = $(valueId);
        const stateEl = $(stateId);
        const value = values[field];
        const present = value !== null && value !== undefined && value !== "";

        valueEl.textContent = present ? String(value) : "NOT DETECTED";
        valueEl.classList.toggle("is-missing", !present);

        const [label, state] = fieldState(
            status,
            present ? value : null,
            (data.field_confidence || {})[field]
        );
        stateEl.textContent = label;
        stateEl.dataset.state = state;
    }

    ocrNote.textContent =
        status === "waiting"
            ? "Point the Nikon at its shooting-information screen, then press READ CAMERA SETTINGS. OCR runs once per click — never in the background."
            : status === "scanning"
                ? "Capturing exactly one frame and running exactly one OCR pass. Please wait."
                : status === "review"
                    ? "Check each value against the camera display. Nothing is sent to the AI until you press CONFIRM SETTINGS."
                    : status === "confirmed"
                        ? "These values are confirmed and will accompany AI questions. A new scan immediately replaces them."
                        : (data.error || "The scan failed. No settings were confirmed.") +
                          " Press READ AGAIN to take a fresh single-frame reading.";

    setAIContext(metadataState.confirmed);
    syncMetadataControls();
}

function renderFailed(message) {
    renderMetadata({
        status: "failed",
        scan_id: null,
        values: EMPTY_VALUES(),
        field_confidence: {},
        confirmed: false,
        confirmed_values: null,
        error: message,
        updated_at: null
    });
}

// Exactly one cached-state request on page load. This endpoint never runs OCR.
async function loadMetadataState() {
    try {
        const data = await requestJson("/api/camera/metadata", { cache: "no-store" });
        renderMetadata(data);
    } catch (error) {
        console.error("Cached metadata error:", error);
        renderMetadata({
            status: "waiting",
            scan_id: null,
            values: EMPTY_VALUES(),
            field_confidence: {},
            confirmed: false,
            confirmed_values: null,
            error: null,
            updated_at: null
        });
        ocrNote.textContent = "Cached settings could not be loaded. The camera and scan controls are unaffected.";
    }
}

async function scanMetadata() {
    if (scanInProgress) return;

    if (!cameraRunning) {
        toast("Start the camera before reading its settings.", "error");
        return;
    }

    scanInProgress = true;

    // A new scan invalidates any prior confirmation immediately in the UI.
    renderMetadata({
        status: "scanning",
        scan_id: null,
        values: EMPTY_VALUES(),
        field_confidence: {},
        confirmed: false,
        confirmed_values: null,
        error: null,
        updated_at: null
    });
    syncMetadataControls();

    try {
        const data = await requestJson("/api/camera/metadata/scan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: "{}"
        });

        renderMetadata(data);
        toast("One frame read. Review the detected values.");
    } catch (error) {
        if (error.data && error.data.status) {
            renderMetadata(error.data);
        } else {
            renderFailed(error.message);
            if (!cameraRunning) {
                // The camera may have stopped while the request was in flight.
                refreshStatus();
            }
        }
        toast(error.message, "error");
        console.error("OCR scan error:", error);
    } finally {
        scanInProgress = false;
        syncMetadataControls();
    }
}

async function confirmMetadata() {
    if (confirmInProgress) return;

    if (!metadataState.scan_id) {
        toast("Read the camera settings before confirming.", "error");
        return;
    }

    confirmInProgress = true;
    syncMetadataControls();

    try {
        const data = await requestJson("/api/camera/metadata/confirm", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ scan_id: metadataState.scan_id })
        });
        renderMetadata(data);
        toast("Settings confirmed. They will be used by the AI assistant.");
    } catch (error) {
        if (error.data && error.data.status) {
            renderMetadata(error.data);
        }
        toast(error.message, "error");
        console.error("Metadata confirm error:", error);
    } finally {
        confirmInProgress = false;
        syncMetadataControls();
    }
}

async function resetMetadata() {
    if (scanInProgress || confirmInProgress) return;

    try {
        const data = await requestJson("/api/camera/metadata/reset", { method: "POST" });
        renderMetadata(data);
        toast("Camera settings cleared.");
    } catch (error) {
        toast(error.message, "error");
        console.error("Metadata reset error:", error);
    }
}

scanBtn.addEventListener("click", scanMetadata);
readAgainBtn.addEventListener("click", scanMetadata);
confirmBtn.addEventListener("click", confirmMetadata);
resetBtn.addEventListener("click", resetMetadata);


// ------------------------------------------
// AI ENGINE STATUS
// ------------------------------------------

function shortModelName(model) {
    if (!model) return "NVIDIA NIM";
    const lowered = model.toLowerCase();
    if (lowered.includes("mistral")) return "Mistral Large 4";
    if (lowered.includes("nemotron-3-nano-omni")) return "Nemotron 3 Nano Omni";
    if (lowered.includes("nemotron")) return "Nemotron 3.5 VL";
    return model.length > 28 ? model.slice(0, 28) + "…" : model;
}

function setAIChecking() {
    aiStatusDot.classList.remove("connected");
}

async function refreshAIStatus() {
    try {
        const data = await requestJson("/api/ai/status");

        if (!data.initialized) {
            throw new Error(data.message || "AI engine unavailable.");
        }

        if (!aiReady && chat.children.length === 1 && !chat.querySelector(".msg.user")) {
            chat.querySelector(".bubble").textContent =
                "Hi! I'm your photography assistant. Scan and confirm your camera settings if you want advice based on the current exposure — or just ask a general photography question.";
        }

        aiReady = true;

        aiStatusDot.classList.add("connected");
        aiStatusText.textContent = "AI ENGINE READY";
        aiModelName.textContent = shortModelName(data.cloud_model);
        aiModelName.title = data.fallback_model
            ? `${data.cloud_model} (fallback: ${data.fallback_model})`
            : (data.cloud_model || "");

        aiProcessorStatus.textContent = "ONLINE";
        aiProcessorStatus.className = "tag online";

        askAiBtn.disabled = aiRequestInProgress;
    } catch (error) {
        aiReady = false;

        setAIChecking();
        aiStatusText.textContent = "AI ENGINE UNAVAILABLE";

        aiProcessorStatus.textContent = "OFFLINE";
        aiProcessorStatus.className = "tag offline";

        askAiBtn.disabled = true;

        console.error("AI status error:", error);
    }
}


// ------------------------------------------
// ASK THE AI (no OCR, no client metadata)
// ------------------------------------------

async function askAI() {
    if (aiRequestInProgress || !aiReady) return;

    const question = aiQuestion.value.trim();

    if (!question) {
        toast("Please enter a photography question.", "error");
        aiQuestion.focus();
        return;
    }

    aiRequestInProgress = true;
    askAiBtn.disabled = true;

    addMessage("user", question);

    aiQuestion.value = "";
    autoGrow();
    updateCount();

    aiLoading.hidden = false;
    chat.appendChild(aiLoading);
    scrollChat();

    try {
        // The backend uses only its own confirmed metadata and a fresh frame.
        // No OCR is triggered by this request.
        const data = await requestJson("/api/ai/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question })
        });

        aiLoading.hidden = true;

        const bubble = addMessage("ai", "");
        await typeInto(bubble, data.answer || "The AI returned an empty response.");

        if (data.model) {
            aiModelName.textContent = shortModelName(data.model);
            aiModelName.title = data.model;
        }
        if (data.notice) toast(data.notice);
    } catch (error) {
        aiLoading.hidden = true;

        const details = error.detail ? ` — ${error.detail}` : "";
        const bubble = addMessage("ai", "Error: " + error.message + details);
        bubble.closest(".msg").classList.add("error");

        console.error("AI request error:", error);
    } finally {
        aiRequestInProgress = false;
        aiLoading.hidden = true;
        askAiBtn.disabled = !aiReady;
    }
}

askAiBtn.addEventListener("click", askAI);

aiQuestion.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        askAI();
    }
});

$("chips").addEventListener("click", (e) => {
    const chip = e.target.closest(".chip-btn");
    if (!chip) return;
    aiQuestion.value = chip.dataset.q;
    autoGrow();
    updateCount();
    aiQuestion.focus();
});

function autoGrow() {
    aiQuestion.style.height = "auto";
    aiQuestion.style.height = Math.min(aiQuestion.scrollHeight, 140) + "px";
}
function updateCount() {
    charCount.textContent = `${aiQuestion.value.length} / ${aiQuestion.maxLength}`;
}
aiQuestion.addEventListener("input", () => { autoGrow(); updateCount(); });


// ------------------------------------------
// THEME + CLOCK
// ------------------------------------------

(function initTheme() {
    let saved = null;
    try { saved = localStorage.getItem("nikon-theme"); } catch (_) { /* storage unavailable */ }

    if (saved === "light" || saved === "dark") {
        document.documentElement.dataset.theme = saved;
    }
})();

$("themeBtn").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("nikon-theme", next); } catch (_) { /* ignore */ }
});

function tickClock() {
    $("clock").textContent = new Date().toLocaleTimeString([], { hour12: false });
}
tickClock();
setInterval(tickClock, 1000);


// ------------------------------------------
// VISUAL EFFECTS: cursor spotlight + button ripple
// ------------------------------------------

document.querySelectorAll(".tilt-glow").forEach((el) => {
    el.addEventListener("pointermove", (e) => {
        const r = el.getBoundingClientRect();
        el.style.setProperty("--mx", (e.clientX - r.left) + "px");
        el.style.setProperty("--my", (e.clientY - r.top) + "px");
    });
});

document.querySelectorAll(".btn, .send-btn").forEach((btn) => {
    btn.addEventListener("pointerdown", (e) => {
        if (btn.disabled) return;

        const r = btn.getBoundingClientRect();
        const size = Math.max(r.width, r.height);
        const dot = document.createElement("span");

        dot.className = "ripple";
        dot.style.width = dot.style.height = size + "px";
        dot.style.left = (e.clientX - r.left - size / 2) + "px";
        dot.style.top = (e.clientY - r.top - size / 2) + "px";

        btn.appendChild(dot);
        dot.addEventListener("animationend", () => dot.remove());
    });
});


// ------------------------------------------
// INITIALIZATION
// ------------------------------------------

updateCount();
setAIContext(false);
refreshStatus();
refreshAIStatus();
loadMetadataState();      // one cached read; it never runs OCR

// Camera and AI availability are polled. OCR is NOT polled.
setInterval(refreshStatus, 2000);
setInterval(refreshAIStatus, 15000);
