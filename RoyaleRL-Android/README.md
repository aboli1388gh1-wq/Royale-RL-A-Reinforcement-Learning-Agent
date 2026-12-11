# RoyaleRL-Android (Termux + native Android capture app)

This is an Android-oriented runtime for the existing `RoyaleRL` project. It keeps every original checkpoint and the trained DecisionTransformer/MobileNetV2 architectures intact. Python inference runs locally in Termux on CPU; the Android app uses `MediaProjection` for frames and an opt-in Accessibility service for taps. No cloud/API service is used.

> **Honest compatibility status (verified 2026-12-11):**
> * The Python backend was executed here on **CPython 3.13.13 + torch 2.9.1 + torchvision 0.24.1, `torch.cuda.is_available() == False`**, built from source on x86-64. Both original checkpoints load strictly, CPU inference runs, and a real frame reaches a decoded action. **21/21 tests pass with 0 skipped** (`python -m unittest discover -s tests -v`).
> * **Termux's native `python-torch` / `python-torchvision` do not work with Python 3.13.13.** Termux currently builds those packages for its own Python **3.14.10** (torch 2.15.0, torchvision 0.29.2), so `cp313` cannot load them and pip's `manylinux` cp313 wheels link against glibc libraries Android does not provide. This was not assumed — it follows from the Termux package metadata. See "PyTorch on Termux" below for the two supported options.
> * The APK is built, signed and signature-verified here, and its minimum-SDK usage was audited. **It has not been run on a physical device**: this environment has no emulator, no `adb`, no ARM64 Android runtime and no screen to capture. Everything below distinguishes what was measured from what still needs a device.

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

1. **PyTorch on Termux (verified, not assumed):** `pkg install python-torch python-torchvision` installs packages built for Termux's own Python, which is **3.14.10** at the time of writing, against `libpython3.14`. A `python3.13` interpreter cannot import them (`ModuleNotFoundError` / ABI mismatch), and `pip install torch` selects a `manylinux` wheel that needs glibc + `nvidia-*` CUDA libraries Android does not have. There are exactly two working options:
   * **(a) Recommended — let Termux's packages own Python.** Install `python-torch python-torchvision` and run the backend with Termux's `python` (3.14.x). This changes the interpreter version; it is the only configuration in which native ARM64 wheel-free PyTorch is available today. The backend source is version-agnostic pure Python, but this exact pairing was **not** executed here, because no ARM64 Android userland was available.
   * **(b) Keep 3.13.13 exactly.** Then no PyTorch build is loadable on the device, so the RL policy cannot run. The backend now degrades honestly: `/start` reports the model as not loaded, the app shows the exact import error in its status pane, and no taps are sent. Card classification, image decoding, elixir tracking and the state/HTTP layer still work if you supply any working torch build.
   Neither option loads CUDA, neither downloads models, and no weights are substituted. The app reports import/load errors instead of pretending inference succeeded.

2. **Enemy detector:** `enemy_boundary_detector.pt` is a large (~103 MB) serialized YOLO training checkpoint whose pickle refers to repository-specific YOLO Python classes. The old `vision.py` calls `torch.hub.load('WongKinYiu/yolov9', ...)`, which requires a desktop-oriented PyTorch/HUB setup and network code retrieval. Loading a full Python YOLO object directly from this checkpoint in a sandboxed Android Python process is unsafe and not a portable state-dict load. The file is preserved, but detection is disabled and the state returns `enemies: []` with an explicit status. To enable it, provide the exact matching YOLO implementation/dependency and export/test an Android-supported inference artifact; no reliable compatible alternative can be inferred from the checkpoint alone.
3. **Tower OCR/time:** old code depended on EasyOCR. It is not included because its runtime/model footprint and native dependency chain are unsuitable for this Android-targeted pipeline. Tower OCR fields stay present as `None` and are never invented. This means tower-health rewards/state are not visually available. Elixir uses the original template images with a NumPy correlation routine; card classification uses the trained model.
4. **Menu anchors:** the Android client captures the screen and supplies frames but does not autonomously navigate menu/post-battle screens. The policy loop is intended to operate while the game is already in a battle. The old `GameStateManager`'s desktop `ImageGrab`/OpenCV anchor flow is not imported.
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

   The script installs NumPy, Pillow, PyTorch, and torchvision from Termux's native package repository, checks imports and CPU mode, then creates a venv that can see those native packages. It may upgrade Termux Python to match the packages; check `python --version` afterward. If you must stay on Python 3.13.13, stop if the native imports fail rather than installing an ABI-mismatched wheel. The script does not install CUDA or download models; it uses the checkpoint files already in the cloned repository.
3. Start the local server from `RoyaleRL-Android`:

   ```sh
   . .venv/bin/activate
   python -m backend.server
   ```

   It listens on `127.0.0.1:8765` and has no internet-facing endpoint. Leave Termux running and exempt it from aggressive battery optimization if Android terminates its process.
4. Build or download the APK (see "Build the native APK"), install it with `adb install -r royalerl-android-debug.apk` (or a file manager), and open it. Tap **Enable tap control** to enable its Accessibility service if you want the agent to send taps. Android requires this explicit user grant; without it, frames and inference still run, but decisions are logged and not tapped.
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
#    sha256 ef3b10bdd42bbf838a7b31d1bfb8685981b9321d57c4fcc83185cf44827dec98, 33,831 bytes
python3 tools/android/resolve_refs.py build/outputs/apk/debug/app-debug.apk \
    --api-versions "$ANDROID_SDK/platforms/android-36/data/api-versions.xml"
#    framework references checked: 131 | newer than minSdk 26: 0
```

The APK is signed with the standard debug key (`CN=Android Debug`) using v1+v2+v3 schemes and reports `minSdkVersion 26`, `targetSdkVersion 36`, `versionName 1.1`. It contains only Java bytecode and resources — the Python backend runs in Termux — so backend changes never require an APK rebuild.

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

Measured result on CPython 3.13.13 / torch 2.9.1 / torchvision 0.24.1 (CPU): **21 tests, 21 passed, 0 failed, 0 skipped, 6.4 s**. Nothing is skipped silently: if PyTorch is missing the model tests fail with an explicit message instead of reporting success.

What the suite actually does:

* loads `rl_agent.pt` and `hand_classifier_best.pth` with `torch.load(map_location="cpu", weights_only=True)` and a **strict** `load_state_dict`, then asserts every parameter is on CPU;
* verifies the original files are byte-identical (SHA-256) before and after the run;
* runs the classifier on 72 real captures from `sorted_data/cards` (72/72 = 1.000) and the RL model's forward pass for the original `(1, 1, 57780)` output shape;
* composes a real screenshot (anchor + four real card sprites + real elixir template at 1080x2400), runs one complete frame-to-decision cycle, and checks the tap coordinates the app would use;
* rejects malformed frames with JSON errors and exercises the loopback HTTP bridge end to end (`/health`, `/start`, `/frame`, `/status`, `/stop`, 409 after stop).

The debug APK compiles, signs and passes a minimum-SDK audit here, but it still needs installation and capture/tap testing on a physical Android 16 ARM64 device.

## Data and safety

No online learning or dataset loading is performed in normal inference. Existing training scripts remain untouched. The service reports resident and available RAM, caps frame uploads at 16 MiB, defaults to refusing model startup below 256 MiB free, and pauses inference below 128 MiB free (both thresholds can be changed with `ROYALERL_MIN_FREE_RAM_MB`). Allocation failures stop processing and are surfaced to the UI. This bot uses screen capture and Accessibility input; use only where permitted by the game and its terms. Automatic taps may make unintended gameplay moves. The API is bound to loopback and only accepts local requests. The Android manifest permits cleartext only because the frame bridge is device-local HTTP; do not expose or port-forward this service.
