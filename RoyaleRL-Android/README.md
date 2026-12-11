# RoyaleRL-Android (Termux + native Android capture app)

This is an Android-oriented runtime for the existing `RoyaleRL` project. It keeps every original checkpoint and the trained DecisionTransformer/MobileNetV2 architectures intact. Python inference runs locally in Termux on CPU; the Android app uses `MediaProjection` for frames and an opt-in Accessibility service for taps. No cloud/API service is used.

> **Honest compatibility status:** Termux provides native ARM64 packages for PyTorch and torchvision; use those packages, not pip wheels. This checkout itself has no PyTorch, Android SDK, or attached device, so model loading and device behavior are not tested here. Termux package builds follow Termux's current Python ABI and may upgrade Python from 3.13 to the repository version. If Python 3.13.13 must remain exact, first verify that the installed native `python-torch` and `python-torchvision` packages import under that interpreter. The app reports import/load errors instead of pretending inference succeeded.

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

1. **PyTorch on Termux:** install the native `python-torch` and `python-torchvision` packages from Termux's package repositories; do not `pip install torch` or use Linux manylinux wheels on Android. These packages are built against the Termux Python ABI and may upgrade the system Python. Verify the actual environment with `python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())'`; CUDA must print `False`. Python 3.13.13 compatibility depends on the package ABI currently offered by the Termux mirror; this checkout could not test that. If imports fail, don't proceed to gameplay. No exported or replacement weights are fabricated here.
2. **Enemy detector:** `enemy_boundary_detector.pt` is a large (~103 MB) serialized YOLO training checkpoint whose pickle refers to repository-specific YOLO Python classes. The old `vision.py` calls `torch.hub.load('WongKinYiu/yolov9', ...)`, which requires a desktop-oriented PyTorch/HUB setup and network code retrieval. Loading a full Python YOLO object directly from this checkpoint in a sandboxed Android Python process is unsafe and not a portable state-dict load. The file is preserved, but detection is disabled and the state returns `enemies: []` with an explicit status. To enable it, provide the exact matching YOLO implementation/dependency and export/test an Android-supported inference artifact; no reliable compatible alternative can be inferred from the checkpoint alone.
3. **Tower OCR/time:** old code depended on EasyOCR. It is not included because its runtime/model footprint and native dependency chain are unsuitable for this Android-targeted pipeline. Tower OCR fields stay present as `None` and are never invented. This means tower-health rewards/state are not visually available. Elixir uses the original template images with a NumPy correlation routine; card classification uses the trained model.
4. **Menu anchors:** the Android client captures the screen and supplies frames but does not autonomously navigate menu/post-battle screens. The policy loop is intended to operate while the game is already in a battle. The old `GameStateManager`'s desktop `ImageGrab`/OpenCV anchor flow is not imported.
5. **Decision validity:** the saved action space represents hand-slot/grid choices. The backend rejects no-op, non-hand slots, empty/unknown cards, and cards whose elixir cost exceeds the observed elixir. This prevents out-of-bounds taps. When elixir is not recognized, it is treated conservatively as zero.
6. **Aspect ratio:** screen frames are resized to the legacy 565x1007 plane, and taps are proportionally mapped back to the physical display. UI scaling, game letterboxing, landscape mode, or a changed game layout may need calibration. Test with Accessibility disabled first.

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
4. Build/install the Android app using the steps below and open it. Tap **Enable tap control** to enable its Accessibility service if you want the agent to send taps. Android requires this explicit user grant; without it, frames and inference still run, but decisions are logged and not tapped.
5. Open the game and return to RoyaleRL-Android. Tap **Start**, then approve Android's MediaProjection screen-capture prompt. The native app starts the model load once, captures at a capped ~1.4 FPS, and posts JPEG frames to the local Termux server. Tap **Stop** to stop capture/inference. Termux's startup command remains `python -m backend.server`.

Check backend without the app:

```sh
curl http://127.0.0.1:8765/health
curl http://127.0.0.1:8765/status
```

The first `POST /start` is intentionally triggered by the Android app so model loading status appears in the UI. An error like `CPU PyTorch is not installed` means models have not been loaded and inference is not running.

## Build the native APK

A debug APK is built by the **Android debug APK** GitHub Actions workflow. Download its `RoyaleRL-Android-debug-apk` artifact from the successful run at [Actions](https://github.com/aboli1388gh1-wq/Royale-RL-A-Reinforcement-Learning-Agent/actions/workflows/android-apk.yml). This confirms compilation only; it is not a physical-device test. To build locally, use Android SDK Platform 36, JDK 17, Gradle 8.14+, and accepted SDK licenses. `android/` contains the Gradle source project; no wrapper binary is vendored.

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

Image decoding/resizing/card crops, checkpoint architecture dimensions, and legacy-shaped state construction are independent tests. Model tests actually load the original files, assert CPU placement, run classifier inference, run RL inference, and exercise a full frame-to-decision cycle. They are skipped when PyTorch/torchvision cannot import; a skip is **not** a successful model test. On a properly configured Termux/device environment, rerun and require those tests to pass before treating the model path as verified. The debug APK compiles in GitHub Actions, but still needs installation and capture/tap testing on a physical Android 16 device.

## Data and safety

No online learning or dataset loading is performed in normal inference. Existing training scripts remain untouched. The service reports resident and available RAM, caps frame uploads at 16 MiB, defaults to refusing model startup below 256 MiB free, and pauses inference below 128 MiB free (both thresholds can be changed with `ROYALERL_MIN_FREE_RAM_MB`). Allocation failures stop processing and are surfaced to the UI. This bot uses screen capture and Accessibility input; use only where permitted by the game and its terms. Automatic taps may make unintended gameplay moves. The API is bound to loopback and only accepts local requests. The Android manifest permits cleartext only because the frame bridge is device-local HTTP; do not expose or port-forward this service.
