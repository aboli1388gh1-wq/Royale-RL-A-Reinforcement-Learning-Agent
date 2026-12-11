# RoyaleRL-Android (Termux + native Android capture app)

This is an Android-oriented runtime for the existing `RoyaleRL` project. It keeps every original checkpoint and the trained DecisionTransformer/MobileNetV2 architectures intact. Python inference runs locally in Termux on CPU; the Android app uses `MediaProjection` for frames and an opt-in Accessibility service for taps. No cloud/API service is used.

> **Honest compatibility status (verified 2026-12-11):**
> * The Python backend was previously executed here on **CPython 3.13.13 + torch 2.9.1 + torchvision 0.24.1 CPU**; both base checkpoints loaded strictly and a real frame reached a decoded action. The current parity edits (screen anchors, optional YOLO/EasyOCR, reward and episode recorder) were added after that run and **have not had the full test suite or runtime exercised**. Seventeen targeted tests covering geometry, anchors, OCR-template reading, reward, exploration legality, replay persistence, and file integrity passed using temporary NumPy/Pillow installs. The complete 28-test suite and torch-backed model/trainer tests were not run because PyTorch is absent; EasyOCR/YOLO remain untested.
> * **Termux package compatibility varies by repository snapshot.** A live Termux install on 2026-12-11 used Python 3.13.13, `python-torch` 2.11.0 and `python-torchvision` 0.27.0; imports succeeded. This does not validate the newly added EasyOCR/YOLO path, which remains opt-in and untested on-device.
> * APK v1.4 has been rebuilt and cryptographically verified. It keeps taps off at launch and sends the tap-opt-in flag with each frame so the backend will not learn from unapplied recommendations. It has not been installed or exercised on a physical device. Python parity/training code remains in Termux, not embedded in the APK.

## Repository changes and preserved files

The new implementation is in `RoyaleRL-Android/`; existing project files and data remain in `RoyaleRL/`. The implementation opens the original files in place, without copying or renaming weights:

- `RoyaleRL/rl_agent.pt` — original RL state dict; selected as the active inference checkpoint.
- `RoyaleRL/rl_agent_final.pt` — preserved unchanged; may be selected by changing the loader path.
- `RoyaleRL/hand_classifier_best.pth` — original classifier state dict.
- `RoyaleRL/enemy_boundary_detector.pt` — preserved unchanged, but not loaded by the Android backend (compatibility details below).
- `RoyaleRL/class_names.txt` and `RoyaleRL/sorted_data/elixir/` — loaded from their original locations.

The Android project has distinct modules for native UI/capture, image processing, strict model loading, RL logic, game state, and HTTP/logging.

## Checkpoint/architecture inspection

The two RL archives were inspected without changing them. `rl_agent.pt` and `rl_agent_final.pt` contain matching parameter shapes, including:

- `embed_state.weight`: `(128, 511)`
- `embed_action.weight`: `(128, 57780)`
- 3 transformer blocks, hidden width 128, one attention head, context length 10
- `predict_action.0.weight`: `(57780, 128)`

`config.py` contains 106 card classes. The preserved 18x30 placement grid yields `(106 + 1) * 540 = 57,780` action outputs (the last card group is the existing no-op category). The state vector remains `1 + 6 + (4 * 106) + (20 * 4) = 511`. The backend duplicates the original forward architecture, checks strict `load_state_dict` compatibility, uses `torch.load(..., map_location="cpu", weights_only=True)`, and does not allocate the legacy 100,000-entry replay buffer or optimizer during inference.

The card checkpoint parameter names/shapes match torchvision MobileNetV2 and end with an 11-class classifier. `class_names.txt` also contains 11 labels. Runtime loading is strict, on CPU.

## Known incompatibilities and behavior

1. **PyTorch on Termux:** install `python-torch` and `python-torchvision` from Termux's native package repository and use the same Termux `python` interpreter. Package versions and Python ABIs change over time. A live install on 2026-12-11 reported Python 3.13.13, torch 2.11.0 and torchvision 0.27.0, and all imports succeeded. The installer now checks the imports actually present instead of assuming a fixed ABI. Avoid pip manylinux/CUDA wheels on Android. In that same device session, loading the checkpoints was not verified because the backend's RAM guard reported less than 256 MB available; no model substitution or CUDA is used.

2. **Original enemy detector — adapter connected, runtime unverified:** `backend/legacy_vision.py` follows the same `torch.hub.load('WongKinYiu/yolov9', 'custom', path=...)` loading route and 640x640 resize / 0.30 confidence / reference-space boxes as `RoyaleRL/vision.py`. `FrameProcessor` now calls it when loaded. Set `ROYALERL_FULL_VISION=1` before starting the backend to opt in. This also requires importable OpenCV and EasyOCR plus a successful Torch Hub load of the ~103 MB serialized YOLO checkpoint; these have **not** been installed or executed in Termux, so this mode is experimental and may fail at startup. Default remains off so the known card/policy path still starts. If it is off, `enemies` remains empty and status says detection is unavailable.
3. **Original tower OCR — adapter connected, runtime unverified:** the opt-in vision module calls EasyOCR on the original six tower regions and returns OCR text for the existing state vector/reward code. The OCR dependency/model download, numerical accuracy, and resource use have **not** been validated on Xiaomi/Termux. Default-off states retain `None`, not fabricated tower values. Elixir continues using the original templates.
4. **Screen and learning parity:** original menu/battle/result anchors, crown outcome scoring, and reward terms are connected. Epsilon-greedy action selection mirrors the original agent: legal cards/positions are sampled at epsilon 1.0, and after a successful training pass whose policy audit observes more than one action, epsilon decays by 0.99 to a 0.1 floor; otherwise exploration stays high. With training disabled it stays at 1.0 rather than handing control back to the audited state-independent checkpoint. Actions are rate-limited to one per two seconds, matching the original runbot loop. Tap-authorized episodes are added to a persistent float32 replay buffer capped at 1,024 transitions by default. Training then uses the original DecisionTransformer and cross-entropy objective, writes a separate adaptive checkpoint, and never overwrites `rl_agent.pt`. It is enabled by default after 100 real tap-authorized transitions when at least 512 MB is available for optimizer state; set `ROYALERL_TRAIN_ON_DEVICE=0` to disable it. The default budget is 10 batch-1 updates per completed episode, deliberately smaller than desktop's 500 updates with batch 64; it is not device-benchmarked or proven to improve win rate. Important: the original Agent.train objective is cross-entropy imitation of stored actions, not reward-weighted RL (reward is only a model input), so faithfully porting it does not itself guarantee stronger play. `/status` reports epsilon, replay size, training state and the adaptive checkpoint path.
5. **Decision validity:** the saved action space represents hand-slot/grid choices. The backend rejects no-op, non-hand slots, empty/unknown cards, and cards whose elixir cost exceeds the observed elixir. This prevents out-of-bounds taps. When elixir is not recognized, it is treated conservatively as zero.
6. **Aspect ratio and window mapping (measured):** a real 1080x2400 screenshot with the game area at 1080x1924 below a 78 px status bar is now mapped correctly. The "Battle" anchor is found at score 0.98 and the game rectangle is derived from the legacy 565:1007 aspect ratio, so a black navigation strip is not folded into the reference plane; taps are then mapped back to physical pixels (`x * width / 565`, `y * height / 1007`). Landscape mode, in-game UI scaling and a moved/re-skinned battle button still need calibration on the device. The blue/red crown strips turned out to be indistinguishable in grayscale (the blue template matches the red strip at 0.97), so they are no longer used for horizontal bounds.

## Termux install and start

1. Install Termux from a trusted current distribution and allow enough free storage/RAM for Python and approximately 170 MB of original model files. The classifier and RL checkpoint together occupy ~71 MB on disk; in-memory model tensors and Python/native runtime require substantially more.
2. In Termux, clone the project and run its installer:

   ```sh
   pkg update
   pkg install git
   git clone --branch arena/c783247d-royale-rl-a-reinforcement-lear https://github.com/aboli1388gh1-wq/Royale-RL-A-Reinforcement-Learning-Agent.git
   cd Royale-RL-A-Reinforcement-Learning-Agent/RoyaleRL-Android
   bash install_termux.sh
   ```

   The script installs NumPy, Pillow, PyTorch, and torchvision from Termux's native package repository, checks their actual imports and CPU mode, then creates a venv that can see those native packages. Termux may update Python as part of its package upgrades; use the `python` provided by Termux and check the version/import output. The script does not install CUDA or download models; it uses the checkpoint files already in the cloned repository.
3. Start the local server from `RoyaleRL-Android`:

   ```sh
   . .venv/bin/activate
   python -m backend.server
   ```

   It listens on `127.0.0.1:8765` and has no internet-facing endpoint. Leave Termux running and exempt it from aggressive battery optimization if Android terminates its process. The default uses portable card/elixir vision only. To experimentally opt into the unverified original OCR/YOLO route, first install compatible `cv2` and `easyocr` in the Termux Python environment, then launch with `ROYALERL_FULL_VISION=1 python -m backend.server`; startup may fail if EasyOCR model download or Torch Hub YOLO loading is unsupported. Do not treat that mode as working until `/status` says both are active and an actual frame produces expected detections/OCR. Training starts automatically after 100 tap-authorized transitions if at least 512 MB is free; set `ROYALERL_TRAIN_ON_DEVICE=0` to disable it. The app must have its tap checkbox enabled before transitions are accepted. Do not combine full vision and training until each is tested separately on the phone.
4. Build or download the APK (see "Build the native APK"), install it with `adb install -r royalerl-android-debug.apk` (or a file manager), and open it. Automatic taps start **off** every launch; explicitly enable the checkbox only when you choose to test taps. Android Accessibility authorization is separate from that checkbox. With taps off, frames and inference run but decisions are only logged.
5. Open the game and return to RoyaleRL-Android. Tap **Start**, then approve Android's MediaProjection screen-capture prompt. The native app starts the model load once, captures at a capped 2 FPS, and posts JPEG frames to the local Termux server. Tap **Stop** to stop capture/inference. Termux's startup command remains `python -m backend.server`.

Check backend without the app:

```sh
curl http://127.0.0.1:8765/health
curl http://127.0.0.1:8765/status
```

The first `POST /start` is intentionally triggered by the Android app so model loading status appears in the UI. An error like `CPU PyTorch is not installed` means models have not been loaded and inference is not running.

## Build the native APK

Two supported ways to build:

* **Gradle-free local script (used to produce the APK in this repository):** `tools/android/build_apk.sh` needs only aapt2, `javac` 17, d8, zipalign and apksigner — no Gradle, no Maven Central, no `dl.google.com`.
* **Gradle** (the `android/` project) and the GitHub Actions workflow, which only proves compilation.

Verified local build:

```sh
ANDROID_SDK=/path/to/sdk JDK=/path/to/jdk-17 bash tools/android/build_apk.sh
# -> build/outputs/apk/debug/app-debug.apk
#    sha256 bc2e0f97ebe91324ac22dc129c21bea263185eee47dfcbfa9732c4baae9a6e06, 33,831 bytes
python3 tools/android/resolve_refs.py build/outputs/apk/debug/app-debug.apk \
    --api-versions "$ANDROID_SDK/platforms/android-37.0/data/api-versions.xml"
#    framework references checked: 130 | newer than minSdk 26: 0
```

The debug APK is signed with a debug key (`CN=Android Debug`) using v2+v3 schemes and reports `minSdkVersion 26`, `targetSdkVersion 36`, `versionName 1.4` (versionCode 5). It contains only Java bytecode and resources — the Python backend runs in Termux — so backend-only changes do not require an APK rebuild. This release retains the window-aware mapping and makes the tap checkbox off on every fresh launch. Backend parity changes still need to be pulled/installed separately in Termux. Because debug signing keys can differ between builds, uninstall an older copy first if Android reports a signature conflict.

```sh
cd RoyaleRL-Android/android
gradle assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

The APK uses Android MediaProjection foreground service APIs and needs no paid API or cloud account. It targets API 36 and has `minSdk 26`. Screen capture permission is per session. Accessibility is a separate opt-in Android setting and is only used for card/placement taps after Start.

## Tests

From `RoyaleRL-Android`:

```sh
python -m unittest discover -s tests -v
```

The historical 21-test suite measured **21 passed, 0 failed, 0 skipped** on CPython 3.13.13 / torch 2.9.1 / torchvision 0.24.1 (CPU). Two RAM-parser tests and five screen/reward/exploration/replay tests were added later. The current 28-test suite has **not** been run end-to-end: PyTorch is absent from this sandbox. Seventeen tests not requiring PyTorch passed with temporary NumPy/Pillow dependencies; Python compilation and `git diff --check` passed. Full model inference, training, OCR/YOLO, and Termux behavior remain unverified. No tests are silently skipped when PyTorch is missing.

What the suite actually does:

* loads `rl_agent.pt` and `hand_classifier_best.pth` with `torch.load(map_location="cpu", weights_only=True)` and a **strict** `load_state_dict`, then asserts every parameter is on CPU;
* verifies the original files are byte-identical (SHA-256) before and after the run;
* runs the classifier on 72 real captures from `sorted_data/cards` (72/72 = 1.000) and the RL model's forward pass for the original `(1, 1, 57780)` output shape;
* composes a real screenshot (anchor + four real card sprites + real elixir template at 1080x2400), runs one complete frame-to-decision cycle, and checks the tap coordinates the app would use;
* rejects malformed frames with JSON errors and exercises the loopback HTTP bridge end to end (`/health`, `/start`, `/frame`, `/status`, `/stop`, 409 after stop).

The debug APK compiles, signs and passes a minimum-SDK audit here, but it still needs installation and capture/tap testing on a physical Android 16 ARM64 device.

## Data and safety

Training becomes active automatically after 100 transitions only when the app sends the explicit tap-permission header and at least 512 MB is available; set `ROYALERL_TRAIN_ON_DEVICE=0` to disable it. When taps are off, proposed moves are not recorded as executed experience and do not enter replay or decay epsilon. With taps opted in, episodes update the bounded local replay; epsilon decays only after an optimizer pass and policy audit show more than one selected action (the backend can observe the opt-in flag, not prove every accessibility gesture succeeded). The trainer persists weights separately under `~/.royalerl/rl_agent_android_adaptive.pt`, never overwrites the original checkpoint, and its conservative update budget has not been benchmarked on a Xiaomi phone. The service reports resident and available RAM, caps frame uploads at 16 MiB, defaults to refusing model startup below 256 MiB free, and pauses inference below 128 MiB free (both thresholds can be changed with `ROYALERL_MIN_FREE_RAM_MB`). Allocation failures stop processing and are surfaced to the UI. This bot uses screen capture and Accessibility input; use only where permitted by the game and its terms. Automatic taps may make unintended gameplay moves. The API is bound to loopback and only accepts local requests. The Android manifest permits cleartext only because the frame bridge is device-local HTTP; do not expose or port-forward this service.
