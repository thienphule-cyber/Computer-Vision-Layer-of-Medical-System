# Computer Vision Layer

The **Sensing Layer** of the Intelligent Contactless Health Monitoring System with Voice-Controlled Embedded Interface. This service estimates heart rate from a laptop camera using Remote Photoplethysmography (rPPG), activated entirely by voice command through the laptop's microphone — no physical buttons or authentication hardware required.

> **Disclaimer:** This system provides technical, rule-based health estimation for educational and demonstration purposes only. It does not constitute medical diagnosis.

---

## Role in the Overall System
User
│
├── Voice Command ("start monitoring" / "stop monitoring")
│        │
│        ▼
│   Computer Vision Layer  (this repository)
│        │
│        ├── UART -> Arduino UNO R4 WiFi (state notification only)
│        │
│        ▼
│   Face Detection -> ROI Selection -> Lighting Assessment ->
│   Motion Detection -> rPPG Signal Extraction -> Heart Rate Estimation
│        │
│        │  MQTT publish -> topic: vitals/raw
│        ▼
│   Biomedical Analytics Layer (separate project)
│
└── Face Appearance (Camera) ──────────────┘

Unlike earlier iterations of this system (RFID, keypad PIN, physical button), this version uses **offline voice recognition** as the sole activation method. The Arduino no longer initiates sessions — it only receives `START_MONITORING` / `STOP_MONITORING` commands from this layer and displays results.

---

## Features

- **Offline voice control** — recognizes "start monitoring" / "stop monitoring" using Vosk, with no internet dependency (important since the laptop may be connected to Arduino's isolated Access Point network)
- **Startup self-check** — verifies camera, microphone, MQTT broker, and serial connection before accepting voice commands
- **Face detection** — MediaPipe Tasks API, single-subject tracking (highest-confidence face only)
- **ROI extraction** — forehead or cheek region, computed proportionally to the detected face box
- **Signal Quality Assessment (pre-collection)** — before any signal is collected:
  - **Lighting Assessment** — rejects frames that are too dark or overexposed
  - **Motion Detection** — requires the subject to remain still for a minimum number of consecutive frames
- **rPPG signal pipeline** — green-channel extraction → detrend → Butterworth bandpass filter → normalize
- **FFT-based heart rate estimation** — with a signal quality check (confidence score) to reject unreliable readings before publishing
- **Smoothing** — averages recent reliable estimates to reduce jitter
- **Session reset on face loss** — clears the signal buffer and motion baseline when the subject leaves the frame
- **Multi-session support** — after a session ends, the program returns to listening for the next voice command without restarting
- **MQTT publishing** — sends `{"heartRate": ..., "confidence": ...}` to `vitals/raw`
- **Optional live preview window** — face box, ROI status, and current BPM overlay, toggleable for headless operation
- **Centralized logging**

---

## Project Structure
cv_layer/
├── src/
│   ├── config/
│   │   └── settings.py          # Camera, serial, voice, ROI, signal processing config
│   ├── voice/
│   │   └── voice_recognizer.py  # Offline voice command recognition (Vosk)
│   ├── serial_comm/
│   │   └── serial_sender.py     # Sends START_MONITORING / STOP_MONITORING to Arduino
│   ├── face/
│   │   ├── face_detector.py     # MediaPipe Tasks API face detection
│   │   └── roi_extractor.py     # Forehead/cheek ROI extraction
│   ├── rppg/
│   │   ├── signal_extraction.py
│   │   ├── signal_filtering.py
│   │   ├── heart_rate_estimator.py
│   │   ├── lighting_assessment.py   # Pre-collection lighting check
│   │   └── motion_detection.py      # Pre-collection stillness check
│   ├── mqtt/
│   │   └── mqtt_publisher.py
│   ├── utils/
│   │   ├── camera.py
│   │   └── logger.py
│   └── main.py                  # Entry point
├── models/
│   ├── blaze_face_short_range.tflite    # MediaPipe face detection model
│   └── vosk-model-small-en-us-0.15/     # Vosk offline speech recognition model
├── data/recordings/
├── logs/
├── tests/
├── requirements.txt
└── README.md

---

## Requirements

- Python 3.9+
- A webcam accessible to the OS (camera permissions granted)
- A microphone accessible to the OS (microphone permissions granted)
- An Arduino running the Embedded Notification firmware, connected via USB
- A running MQTT broker reachable by this service and the Analytics Layer (e.g. local Mosquitto)

```bash
pip install -r requirements.txt
```

### Downloading required models

**Face detection model (MediaPipe Tasks API):**
```bash
mkdir -p models
curl -L -o models/blaze_face_short_range.tflite \
  https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite
```

**Voice recognition model (Vosk):**
```bash
curl -L -o models/vosk-model.zip \
  https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
unzip models/vosk-model.zip -d models/
```

---

## Configuration

Key settings in `src/config/settings.py`:

- **Camera** — index, resolution, target FPS
- **Serial** — port, baud rate, `SERIAL_START_COMMAND` / `SERIAL_STOP_COMMAND` (must match the Arduino firmware's expected strings)
- **Voice** — model path, sample rate, accepted start/stop phrases, command cooldown
- **Face detection** — model path, confidence threshold, face-lost frame threshold
- **ROI** — region type (forehead/cheeks), sizing ratios
- **Lighting** — min/max acceptable mean brightness
- **Motion** — max allowed displacement between frames, required consecutive still frames
- **Signal processing** — buffer size, bandpass frequency range, estimation interval, minimum signal quality ratio
- **MQTT** — broker address, `vitals/raw` topic

---

## Running the System

```bash
cd src
python main.py
```

On startup, the program runs a self-check (camera, microphone, MQTT, serial) before listening for voice commands. Say **"start monitoring"** to begin a session; press **`q`** in the preview window to end the current session (voice-based stop mid-session is a planned extension — see Limitations below).

```bash
pytest tests/ -v
```

---

## Data Flow

1. User says "start monitoring" — recognized offline via Vosk.
2. This layer sends `START_MONITORING` to the Arduino over serial, then opens the camera.
3. Each frame: detect face → extract ROI → assess lighting → check motion/stillness.
4. Only once lighting and stillness conditions are met: extract signal value, append to buffer.
5. Periodically (once enough samples are buffered): preprocess signal → FFT → estimate heart rate.
6. If the estimate passes the quality check, publish `{"heartRate": ..., "confidence": ...}` to `vitals/raw`.
7. On session end (voice "stop" or preview window `q`), send `STOP_MONITORING` to the Arduino and return to listening for the next voice command.

---

## Example Published Payload

```json
{ "heartRate": 72, "confidence": 91 }
```

---

## Limitations

- **Mid-session voice "stop" is not yet active.** Voice recognition currently runs as a blocking call before each session starts; ending an active session is done via the preview window (`q` key). Running voice recognition on a separate thread would allow voice-based stopping during an active session — see `voice/voice_recognizer.py` for the recognition logic that would need to be adapted.
- Requires reasonably quiet ambient conditions for reliable voice command recognition (Vosk's small model prioritizes speed over noise robustness).

---

## Technical Concepts Demonstrated

Offline speech recognition, Computer Vision (face detection, ROI tracking), Remote Photoplethysmography, biomedical signal processing (bandpass filtering, FFT), pre-acquisition signal quality gating (lighting, motion), serial communication with embedded hardware, MQTT publishing — as the sensing and voice-interface stage of a multi-layer contactless health monitoring system.