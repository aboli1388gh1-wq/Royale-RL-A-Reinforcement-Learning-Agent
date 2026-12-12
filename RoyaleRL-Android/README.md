# RoyaleRL-Android (Termux + native Android capture app)

This is an Android-oriented runtime for the existing `RoyaleRL` project. It keeps every original checkpoint byte-for-byte and preserves strict state-dict parameter compatibility for the DecisionTransformer/MobileNetV2. The Android DecisionTransformer corrects a legacy batch-first attention bug and applies causal attention for training; its behavior therefore still requires model audit and match testing. Python inference runs locally in Termux on CPU; the Android app uses `MediaProjection` for frames and an opt-in Accessibility service for taps. No cloud/API service is used.

> **Honest compatibility status (verified 2026-12-11):**
> * The Python backend was previously executed here on **CPython 3.13.13 + torch 2.9.1 + torchvision 0.24.1 CPU**; both base checkpoints loaded strictly and a real frame reached a decoded action. The current parity edits (screen anchors, optional YOLO/EasyOCR, reward and episode recorder) were added after that run. The current 36-test suite passed on a temporary Linux x86-64 install of CPython 3.11, torch 2.9.1+cu128 and torchvision 0.24.1+cu128 (`torch.cuda.is_available() == False`); this validates CPU execution, not Termux. A 40-state audit measured max logit change 0.02245 but still found argmax index 712 on every probe, so production selects the new heuristic fallback. On 500 seeded synthetic states it proposed a legal move 349 times versus 316 for the fixed-index baseline and produced 121 distinct actions versus 1. This is only a legality/diversity proxy, not evidence of higher win rate. EasyOCR/YOLO and Xiaomi match results remain unverified.
> * **Termux package compatibility varies by repository snapshot.** A live Termux install on 2026-12-11 used Python 3.13.13, `python-torch` 2.11.0 and `python-torchvision` 0.27.0; imports succeeded. This does not validate the newly added EasyOCR/YOLO path, which remains opt-in and untested on-device.
> * APK v1.4 has been rebuilt and cryptographically verified. It keeps taps off at launch and sends both tap permission and the completed Accessibility gesture result so failed/unapplied recommendations are not learned from. It has not been installed or exercised on a physical device. Python parity/training code remains in Termux, not embedded in the APK.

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
4. **Screen and learning parity:** original menu/battle/result anchors, crown outcome scoring, and reward terms are connected. The legacy DecisionTransformer passed strict parameter loading, but its `MultiheadAttention` was created sequence-first while callers supplied batch-first tensors; with a batch of one, the attention sequence had length one and could not connect state to action. The Android implementation uses batch-first causal attention and shifts previous actions so training cannot copy the current target or see future rewards/states. Replay windows stop at match boundaries and per-episode discounted returns weight the cross-entropy imitation loss; old adaptive checkpoints and replay files from the leaky trainer are not reused. The service checks both logit sensitivity and top-action diversity; when logits change but the best index stays constant, it uses a legal heuristic fallback rather than repeating that fixed move. The fallback cycles non-spell cards conservatively, starts a recognized win-condition push only with an elixir reserve, spends heavier near the cap, selects counters for named tank/air threats, places defensive buildings centrally, uses area spells only for multiple detections, and targets a weaker enemy tower lane when OCR is available. This is a meaningful decision-quality correction, **not evidence of higher win rate**: the base weights were trained under the old bug, and the fallback's synthetic legality/diversity advantage must still be checked in real matches. Actions are rate-limited to one per two seconds. Tap-authorized experiences go to a persistent float32 replay buffer capped at 1,024 transitions. Training is enabled by default after 100 gesture-confirmed transitions when at least 512 MB is available; set `ROYALERL_TRAIN_ON_DEVICE=0` to disable. The budget is 10 batch-1 updates per completed episode and has not been benchmarked or shown to improve win rate. `/status` reports policy audit, replay size, training state and adaptive checkpoint path. The Android panel also shows the latest decision status, screen/hand/elixir diagnostics, and a reason when no action was selected. The tap checkbox is read continuously, so switching it off stops subsequent gestures immediately and switching it on does not require restarting capture.
5. **Decision validity:** the saved action space represents hand-slot/grid choices. The backend rejects no-op, non-hand slots, empty/unknown cards, and cards whose elixir cost exceeds the observed elixir. This prevents out-of-bounds taps. When elixir is not recognized, it is treated conservatively as zero.
6. **Aspect ratio and window mapping (measured):** a real 1080x2400 screenshot with the game area at 1080x1924 below a 78 px status bar is now mapped correctly. The "Battle" anchor is found at score 0.98 and the game rectangle is derived from the legacy 565:1007 aspect ratio, so a black navigation strip is not folded into the reference plane; taps are then mapped back to physical pixels (`x * width / 565`, `y * height / 1007`). Landscape mode, in-game UI scaling and a moved/re-skinned battle button still need calibration on the device. The blue/red crown strips turned out to be indistinguishable in grayscale (the blue template matches the red strip at 0.97), so they are no longer used for horizontal bounds.

## Termux install and start

1. Install Termux from a trusted current distribution and allow enough free storage/RAM for Python and approximately 170 MB of original model files. The classifier and RL checkpoint together occupy ~71 MB on disk; in-memory model tensors and Python/native runtime require substantially more.
2. In Termux, clone the project and run its installer:

   ```sh
   pkg update
   pkg install git
   git clone --branch arena/b12bad02-royale-rl-a-reinforcement-lear https://github.com/aboli1388gh1-wq/Royale-RL-A-Reinforcement-Learning-Agent.git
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

### Xiaomi/Termux parity diagnostic

To verify actual screen detection and tower/enemy perception from a saved Xiaomi screenshot, run a non-tapping, non-training diagnostic from the Android backend directory:

```sh
python -m backend.diagnostics --screenshot /path/to/game-screen.png
# Then test the original OCR + YOLO path separately (may download/load large models):
python -m backend.diagnostics --screenshot /path/to/game-screen.png --full-vision
```

The JSON report includes detected screen, hand/confidences, elixir, tower OCR, enemy count, policy audit, and whether the full-vision dependencies loaded. The command never dispatches taps or writes model weights. Run the first command before `--full-vision`; if the latter fails, keep the error text for diagnosis rather than enabling it in the live server.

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

The previously verified debug APK was version 1.4 (versionCode 5). The current source metadata is bumped to version 1.5 (versionCode 6) so a rebuilt APK can update it; this new APK has not yet been built or verified in this environment. The app contains only Java bytecode and resources — the Python backend runs in Termux — so backend-only changes do not require an APK rebuild. Automatic taps remain off on each fresh launch. Backend changes must also be pulled into Termux. Because debug signing keys can differ between builds, uninstall the older copy first if Android reports a signature conflict.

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

The historical 21-test suite measured **21 passed, 0 failed, 0 skipped** on CPython 3.13.13 / torch 2.9.1 / torchvision 0.24.1 (CPU). The current 36-test suite **passed in full** on the temporary Linux x86-64 CPU runtime noted above. It includes strict checkpoint loading, output shape, card-classifier captures, realistic and phone-resolution frame cycles, HTTP bridge behavior, policy audit, reward-weighting, terminal-safe replay, and heuristic fallback. `compileall` and `git diff --check` pass. Corrected model inference is now tested locally. A synthetic 100-transition trainer smoke test completed one optimizer update, but real-episode training quality, EasyOCR/YOLO, and Xiaomi/Termux match outcomes remain unverified.

What the suite actually does:

* loads `rl_agent.pt` and `hand_classifier_best.pth` with `torch.load(map_location="cpu", weights_only=True)` and a **strict** `load_state_dict`, then asserts every parameter is on CPU;
* verifies the original files are byte-identical (SHA-256) before and after the run;
* runs the classifier on 72 real captures from `sorted_data/cards` (72/72 = 1.000) and the RL model's forward pass for the original `(1, 1, 57780)` output shape;
* composes a real screenshot (anchor + four real card sprites + real elixir template at 1080x2400), runs one complete frame-to-decision cycle, and checks the tap coordinates the app would use;
* rejects malformed frames with JSON errors and exercises the loopback HTTP bridge end to end (`/health`, `/start`, `/frame`, `/status`, `/stop`, 409 after stop).

The debug APK compiles, signs and passes a minimum-SDK audit here, but it still needs installation and capture/tap testing on a physical Android 16 ARM64 device.

## Data and safety

Training becomes active automatically after 100 transitions only when the app sends the explicit tap-permission header and at least 512 MB is available; set `ROYALERL_TRAIN_ON_DEVICE=0` to disable it. When taps are off, proposed moves are not recorded as executed experience and do not enter replay or decay epsilon. With taps opted in, the Android client reports Accessibility gesture completion; the backend adds transitions to bounded local replay only when the prior card and placement gestures report success. This confirms the OS accepted the gestures, not that the game registered the move. Epsilon decays only after an optimizer pass and policy audit show more than one selected action. The trainer persists weights separately under `~/.royalerl/rl_agent_android_adaptive_v2.pt`, never overwrites the original checkpoint, and its conservative update budget has not been benchmarked on a Xiaomi phone. The service reports resident and available RAM, caps frame uploads at 16 MiB, defaults to refusing model startup below 256 MiB free, and pauses inference below 128 MiB free (both thresholds can be changed with `ROYALERL_MIN_FREE_RAM_MB`). Allocation failures stop processing and are surfaced to the UI. This bot uses screen capture and Accessibility input; use only where permitted by the game and its terms. Automatic taps may make unintended gameplay moves. The API is bound to loopback and only accepts local requests. The Android manifest permits cleartext only because the frame bridge is device-local HTTP; do not expose or port-forward this service.
