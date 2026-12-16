# BIOPAY — Facial Biometric Authentication for Simulated UPI Payments

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11.0-green.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-orange.svg)
![ONNXRuntime](https://img.shields.io/badge/ONNXRuntime-1.20.1-purple.svg)
![Status](https://img.shields.io/badge/Scope-Academic%20Prototype-lightgrey.svg)

**BIOPAY** is a B.Tech final-year desktop prototype demonstrating a UPI-style payment experience where **automatic frontal facial biometric authentication replaces the UPI PIN**. It combines deep appearance embeddings (**ArcFace**) with 3D geometric shape subspaces (**Grassmann manifold analysis**), **Fernet-encrypted** template storage, and **atomic SQLite ledger** safeguards.

> **Academic Simulation Disclaimer**  
> BIOPAY is strictly an academic demonstration project. All accounts, UPI IDs, bank account numbers, IFSC codes, QR codes, and INR wallet balances (`₹`) are simulated locally in SQLite. There is **no real UPI, NPCI, banking network, or real money transfer**.

---

## Key Features

- **UPI-Style Payment Workflow (`app.py`)**
  - Choose how to send money via **Mobile Number**, **UPI ID**, **Demo Bank Account + IFSC**, or **Scan BIOPAY QR Code**.
  - Resolves recipients to active BIOPAY accounts and displays recipient name and BIOPAY ID before payment.
  - **Automatic frontal-only facial verification**: requires no manual left/right head turns during payment and automatically executes and completes the simulated transfer upon verification (no extra confirmation step).
- **Asymmetric Dual-Factor Biometric Pipeline**
  - **3-Pose Enrollment**: Collects `30` frames (`10 FRONTAL + 10 LEFT + 10 RIGHT`) using 6-point PnP head-pose guidance to build a 5D Grassmann shape subspace (`1404 × 5`) alongside a normalized `512D` frontal ArcFace embedding.
  - **Frontal-Only Payment Verification**: Calibrates the user's neutral pose, captures `10` frontal frames, evaluates live frames via point-to-subspace projection (`compare_landmarks_to_subspace`) against the enrolled 3-pose Grassmann basis, and compares a fresh `512D` ArcFace embedding.
  - **Safe Self-Test**: Includes **Test Facial Authentication** on the **Face Profile** screen and a standalone `test_biometric_auth.py` script that inspect live ArcFace and Grassmann scores without touching balances or templates.
- **Database, Encryption & Payment Safeguards**
  - **Template Encryption**: Serializes NumPy templates (`allow_pickle=False`) and encrypts them with **Fernet** (`~/.banking_biometric_auth/biometric.key` stored outside the project directory).
  - **Account Security**: PBKDF2-HMAC-SHA256 (`310,000` rounds) for local demo accounts, plus optional **Firebase Authentication** email verification and password reset (`firebase_config.json`).
  - **Transaction Integrity**: Enforces authenticated sender matching, `<60 s` freshness, transaction-context binding (`sender|recipient|amount|idempotency_key`), one-time authorization tracking (`used_authorizations`), idempotency keys, atomic wallet debit/credit (`BEGIN IMMEDIATE`), double-entry `ledger_entries`, and `audit_events`.

---

## Biometric & Transaction Pipeline

```mermaid
flowchart TD
    CAM["Webcam (CameraInput, mirror-corrected)"]
    SCRFD["SCRFD (det_10g.onnx) -> Face Box + 5 Keypoints"]
    ALIGN["5-pt Similarity Align (112x112 RGB)"]
    ARC["ArcFace (w600k_r50.onnx) -> 512D L2 Embedding"]
    MP["MediaPipe Face Mesh (468x3 Landmarks)"]
    POSE["HeadPose PnP (Frontal Yaw Check)"]
    GRAS["Grassmann 1404D Normalization & 5D Subspace Projection"]
    GATE["Dual-Factor Gate (ArcFace >= 0.40 AND Grassmann >= 0.70)"]
    TX["AccountManager.send_money() (Fresh One-Time Context Token)"]
    DB["Atomic SQLite Wallet & Double-Entry Ledger"]

    CAM --> SCRFD --> ALIGN --> ARC --> GATE
    CAM --> MP --> POSE --> GRAS --> GATE
    GATE --> TX --> DB
```

---

## Project Structure

```text
Banking_Biometric_Authentication/
├── app.py                          # CustomTkinter desktop GUI (auth, enrollment, UPI-style payments, QR, profile)
├── main.py                         # Legacy CLI biometric registration prototype
├── camera_config.py                # Camera index and mirror-flip configuration
├── firebase_config.example.json    # Template for optional Firebase Auth / Firestore mirroring
├── test_biopay_core.py             # Automated unit & security tests (no webcam/network required)
├── test_biometric_auth.py          # Standalone frontal-only biometric test script (no payments)
├── test_head_pose.py               # Live webcam head-pose diagnostic & calibration tool
├── evaluate_foreign_dataset.py     # Offline benchmark on LFW or image folders -> evaluation_scores.csv
├── BIOPAY_Research_Evaluation.ipynb# Research notebook (metrics, confusion matrices, ROC/PR/DET, latency)
├── models/
│   ├── detection/scrfd/det_10g.onnx        # SCRFD face + 5-landmark detector (16.14 MB)
│   └── recognition/arcface/w600k_r50.onnx  # ArcFace ResNet-50 WebFace600K (166.31 MB)
├── src/
│   ├── account_manager.py          # Accounts, safe SQLite migrations, UPI lookup, atomic send_money()
│   ├── arcface_model.py            # ONNXRuntime ArcFace 512D embedding extractor
│   ├── authentication_manager.py   # 3-pose authenticate() & frontal-only authenticate_frontal()
│   ├── biometric_pipeline.py       # Unified SCRFD + Alignment + ArcFace + MediaPipe + Grassmann wrapper
│   ├── biometric_storage.py        # Encrypted template serialization & storage
│   ├── camera_input.py             # Webcam capture with orientation/mirror handling
│   ├── database_manager.py         # SQLite persistence for encrypted biometric templates
│   ├── encryption_manager.py       # Fernet key management & encrypt/decrypt helpers
│   ├── face_alignment.py           # 5-point affine warp to 112x112 RGB
│   ├── face_detection.py           # Standalone OpenCV Haar Cascade webcam module
│   ├── face_landmarks.py           # Standalone MediaPipe 468-landmark webcam module
│   ├── grassmann_analysis.py       # 1404D normalization, 5D SVD subspaces & projection metrics
│   ├── gui_authentication.py       # Background AuthenticationWorker (guided & frontal-only payment flow)
│   ├── gui_registration.py         # Background RegistrationWorker (3-pose enrollment & replacement)
│   ├── head_pose.py                # 6-point PnP yaw/pitch/roll estimator
│   ├── mediapipe_mesh.py           # MediaPipe Face Mesh wrapper
│   ├── qr_scanner.py               # Background OpenCV QRCodeDetector worker
│   ├── registration_manager.py     # Enrollment, template retrieval & replacement manager
│   └── scrfd_detector.py           # ONNXRuntime SCRFD detector & NMS post-processing
├── test/                           # Component & webcam sanity scripts
└── database/                       # Runtime SQLite DBs (biometric.db, biopay_app.db)
```

---

## Setup & Installation (Windows / PowerShell)

### 1. Prerequisites
- **Python 3.11** (tested on `3.11.0`)
- A working webcam (for live enrollment, QR scanning, and authentication)
- Pretrained ONNX models placed in:
  - `models/detection/scrfd/det_10g.onnx`
  - `models/recognition/arcface/w600k_r50.onnx`

### 2. Create Virtual Environment & Install Dependencies
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

pip install opencv-contrib-python==4.11.0.86 mediapipe==0.10.21 onnxruntime==1.20.1 numpy==1.26.4 scikit-learn==1.9.1 scipy==1.17.1 matplotlib==3.11.2 customtkinter==6.0.0 Pillow==13.0.0 cryptography==51.0.1 qrcode==8.2
```
*(Optional, to execute the evaluation notebook inside VS Code/Jupyter: `pip install ipykernel jupyter`.)*

### 3. Optional Configuration
- **Camera (`camera_config.py`)**: Adjust `CAMERA_INDEX` (`0` by default) and `MIRROR_CAMERA` (`True` by default).
- **Local Demo vs. Firebase Auth**: By default, BIOPAY runs in **Local Demo Authentication** mode. To enable Firebase Authentication, copy `firebase_config.example.json` to `firebase_config.json`, set `"useFirebase": true`, and add your Firebase `apiKey` and `projectId`.
- **Thresholds (Environment Variables)**:
  - `BIOPAY_ARCFACE_THRESHOLD` (default `0.40`)
  - `BIOPAY_GRASSMANN_THRESHOLD` (default `0.70`)

---

## How to Use

### Launch the Desktop Application
```powershell
.\venv\Scripts\python.exe app.py
```

1. **Create an Account & Sign In**: Register with name, email, and password (8+ chars). A unique `BPY********` ID and `₹5,000.00` simulated demo balance are initialized automatically.
2. **Enroll Your Face (`Enroll Face`)**:
   - Give consent and start camera capture.
   - Complete neutral head-pose calibration, capture `10 FRONTAL`, `10 LEFT`, and `10 RIGHT` frames, and capture the final frontal ArcFace template.
3. **Configure Optional Payment Identifiers (`Profile & Security`)**:
   - Optionally add your demo **Mobile Number**, **UPI ID** (e.g. `name@biopay`), **Demo Bank Account Number**, and **Demo IFSC** (e.g. `BPAY0001001`) so other demo accounts can pay you via those identifiers.
4. **Make a UPI-Style Payment (`Send Money`)**:
   - **Step 1**: Choose `Mobile Number`, `UPI ID`, `Bank Account`, or `Scan QR Code` and identify a recipient.
   - **Step 2**: Enter the INR amount and optional note, then click **Proceed to Facial Authentication**.
   - **Step 3**: Look straight at the camera—BIOPAY calibrates your frontal pose, captures 10 frontal frames, verifies both Grassmann and ArcFace templates, and **completes the simulated payment automatically**.
5. **Test Without Paying (`Face Profile` → `Test Facial Authentication`)**:
   - Runs the same frontal-only pipeline to inspect your live ArcFace and Grassmann scores without initiating any transaction.

### Standalone Tools
- **Standalone Biometric Verification Test (no payments, read-only)**:
  ```powershell
  .\venv\Scripts\python.exe test_biometric_auth.py
  # Or target a specific enrolled ID:
  .\venv\Scripts\python.exe test_biometric_auth.py --user-id BPY13042787
  ```
- **Head-Pose Calibration & Diagnostics**:
  ```powershell
  .\venv\Scripts\python.exe test_head_pose.py
  ```
- **Legacy CLI Registration Prototype**:
  ```powershell
  .\venv\Scripts\python.exe main.py
  ```

---

## Testing & Research Evaluation

### 1. Automated Unit & Security Tests
Runs isolated tests for account migration, UPI lookup, atomic double-entry ledger transfers, one-time biometric tokens, frontal Grassmann authentication, and mocked Firebase flows (no webcam or network required):
```powershell
.\venv\Scripts\python.exe -m unittest test_biopay_core -v
```
- **Observed Result**: `16 / 16` tests passed (`0` failures, `0` errors).

### 2. External Dataset Benchmark (LFW)
Evaluates BIOPAY's actual SCRFD + MediaPipe + ArcFace + Grassmann modules offline on **Labeled Faces in the Wild (LFW)** (or any `<subject_id>/<image>.jpg` folder via `--dataset folder --dataset-dir <path>`) and writes `evaluation_scores.csv`:
```powershell
.\venv\Scripts\python.exe evaluate_foreign_dataset.py
```

#### Measured LFW Results (`40` Subjects, `2,170` Trials: `1,770` Genuine, `400` Impostor)

| Decision Mode | Accuracy | Precision | Recall | F1-Score | FAR | FRR | ROC-AUC | EER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ArcFace Only (`>= 0.40`)** | `0.9972` | `1.0000` | `0.9966` | `0.9983` | `0.0000` | `0.0034` | `0.9996` | `0.0008` |
| **Grassmann Only (`>= 0.70`)** | `0.8157` | `0.8157` | `1.0000` | `0.8985` | `1.0000` | `0.0000` | `0.7432` | `0.3169` |
| **BIOPAY Hybrid (AND)** | **`0.9972`** | **`1.0000`** | **`0.9966`** | **`0.9983`** | **`0.0000`** | **`0.0034`** | `0.9996` | `0.0008` |

- **Ablation (`--mean-center` across `25` LFW subjects / `500` trials)**: Uncentered Grassmann (`AUC = 0.7392`, `EER = 33.20%`) vs. Mean-Centered Grassmann (`AUC = 0.6233`, `EER = 41.80%`), showing that in-the-wild expression/pose variance dominates raw 468-landmark residuals while ArcFace provides primary identity separation.

### 3. Research Notebook
Open [BIOPAY_Research_Evaluation.ipynb](file:///d:/Banking_Biometric_Authentication/BIOPAY_Research_Evaluation.ipynb) and click **Run All** to generate unit-test charts, CPU component latency benchmarks, score distributions, confusion matrices, ROC/PR/DET curves, FAR/FRR threshold sweeps, and consolidated paper tables.

---

## Limitations & Future Work

- **Uncalibrated Thresholds**: Default thresholds (`0.40` ArcFace, `0.70` Grassmann) are uncalibrated development defaults (`thresholds_calibrated = False`). At `0.70`, uncentered Grassmann acts as a 3D facial-manifold consistency check rather than an identity separator on real faces.
- **Anti-Spoofing**: Static 2D LFW images do not evaluate presentation attacks (printed photos, screen replay, or 3D masks); dedicated liveness/anti-spoofing datasets (e.g., Replay-Attack, CelebA-Spoof, or RGB-D datasets) are recommended for production hardening.
- **Simulated Payments Only**: Intended solely for academic demonstration and research evaluation.
