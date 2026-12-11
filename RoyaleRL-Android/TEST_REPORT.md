# RoyaleRL-Android — final verification report

Date: 2026-12-11 · Branch: `arena/b12bad02-royale-rl-a-reinforcement-lear` · Updated APK: v1.4 (tap-off default and tap-permission feedback)
Runtime used for every measurement below: **CPython 3.13.13, torch 2.9.1+cu128, torchvision 0.24.1+cu128,
`torch.cuda.is_available() == False`**, NumPy 2.3.4, Pillow 11.3.0, x86-64 Linux (built from source in this
sandbox). No model file was modified: `rl_agent.pt` `035dd8dd…ef6d`, `rl_agent_final.pt` `d6102cbb…49e8`,
`hand_classifier_best.pth` `3423e2b0…30bc`, `enemy_boundary_detector.pt` `bc5f05db…630e`.

## 1. Deliverable

| Item | Value |
| --- | --- |
| APK | `RoyaleRL.apk` (repository root / downloadable asset) |
| Size | 33,831 bytes (0.03 MB) |
| SHA-256 | `bc2e0f97ebe91324ac22dc129c21bea263185eee47dfcbfa9732c4baae9a6e06` |
| Package | `com.royalerl.android` v1.4 (versionCode 5) |
| minSdk / targetSdk | 26 / 36 (Android 16) |
| Signing | debug key `CN=Android Debug`, v2 + v3, verified with `apksigner verify` |
| Contents | Java bytecode + resources only (aapt2 → javac 17 → d8 → zip → apksigner); **no Gradle, no AndroidX, no Maven, no downloads** |

The Python backend runs in Termux, so it is not inside the APK. Install with `adb install -r royalerl-android-debug.apk`
or a file manager.

## 2. Passed — actually executed here

**Models (strict, CPU only), 4/4**
- `rl_agent.pt` loaded with `torch.load(map_location="cpu", weights_only=True)` + **strict** `load_state_dict` — 47 tensors, every parameter on CPU.
- `hand_classifier_best.pth` loaded strictly, MobileNetV2 head `out_features == 11`, all parameters on CPU.
- Forward pass produces the original `(1, 1, 57780)` output.
- Original model files are byte-identical after the run (SHA-256 assertions inside the suite).

**Inference quality**
- Card classifier: **72/72 = 1.000** on real captures from `RoyaleRL/sorted_data/cards`.
- Elixir: **11/11** template digits (0–10) read back correctly from the original 34×26 templates.
- Real screenshot, 1080×2400 (game area 1080×1924 below a 78 px status bar):
  window = `anchor: battle_anchor.PNG` score **0.979**, box `[0, 78, 1080, 2003]`;
  hand = `['knight','archers','giant','musketeer']` at confidence `0.995 / 0.974 / 0.978 / 0.917`;
  elixir = `7.0`; action = `play_card, card_slot 1, card 'archers', position [296, 601], raw_index 712`.
  With detected window `[0, 78, 1080, 2003]`, the native app now maps that target through the game rectangle to `(566, 1227)`; the former full-screen-only transform incorrectly yielded about `(566, 1432)`.
- Performance on CPU: **115–145 ms per full cycle (~7–8.7 FPS)**, well above the app's 2 FPS target.

**HTTP bridge (live process on `127.0.0.1:8765`)**
- `GET /health` → 200 `{"ok": true}`; `POST /start` → 200, both models reported loaded, `device: CPU only`, `error: null`.
- `POST /frame` (JPEG) → 200 with state + action; `GET /status` → frames, fps, RAM, policy audit, explicit `enemy_detector: disabled`, `tower_ocr: unavailable`.
- Malformed JPEG → 422 JSON, empty body → 422 JSON, `/stop` → 200 `running: false`, frame after stop → 409.

**Current parity work (not an end-to-end pass)**
- Added original-state anchor classification, optional calls into the original EasyOCR/YOLOv9 loading/inference path, legacy reward terms, epsilon-greedy actions, persistent bounded float32 replay, and the original model/loss trainer. After 100 tap-authorized transitions it trains automatically by default only when at least 512 MB is available; 10 batch-1 updates save separate adaptive weights and never overwrite base weights. Set ROYALERL_TRAIN_ON_DEVICE=0 to disable. Training runtime and learning quality have not been validated on Termux/device.
- The original 21-test suite passed earlier. Two RAM-parser and five screen/reward/replay tests were added later. Current total is 28; 17 tests not requiring PyTorch passed in this sandbox (using temporary NumPy/Pillow installs). The full suite and torch-backed model/trainer tests were not run because PyTorch is absent. `compileall` and `git diff --check` passed. Physical Termux/phone validation is still required.

**APK**
- Rebuilt as v1.4 (versionCode 5) from `tools/android/build_apk.sh` with SDK 37 platform + build-tools 36.1.0 + JDK 17. `apksigner verify` passes (v2/v3), `unzip -t` is clean, `minSdk 26`, `targetSdk 36`.
- Taps are disabled on every fresh app launch; the client sends the tap-permission flag with each frame. Backend only records action transitions for learning when taps were explicitly allowed. APK contains Android Java/resources only; Python backend parity/training code must be obtained separately in Termux.
- API audit (`tools/android/resolve_refs.py`): **130 framework references, 0 newer than minSdk 26** (7 unresolved framework lookups: `Image/ImageReader.close`, `TextUtils$SimpleStringSplitter.hasNext/setString`, `CheckBox.isChecked/setChecked`, `LinearLayout.addView(View,LayoutParams)`).

## 3. Findings that changed the code (found by testing, not assumed)

1. **Window detection was broken on real phone resolutions.** The anchors are 565×1007 captures; a 1080-wide screenshot never matched. Detection now runs on a width-normalized copy and the game rectangle is derived from the legacy aspect ratio, so a black navigation strip is no longer squeezed into the reference plane.
2. **The blue/red crown strips cannot bound the window horizontally.** In grayscale the blue template matches the red strip at **0.97**; relying on them cropped the window to `[726, 78, 1078, 705]` and every card became `giant`. They are no longer used.
3. **Elixir reading was mis-scaled.** The templates are native-resolution crops, so scaling the crop by 0.76 broke matching; all 11 now read correctly at native scale.
4. **Two initial test failures were bad expectations in the new tests, not runtime bugs** — proven independently before changing anything: `decode_action(172)` really is `[296, 601]` (ix=5, iy=22 of the 18×30 grid, matching `RoyaleRL/agent.py`), and a 1080×2400 frame must contain reference-scaled cards *plus* an anchor.
5. **Native tap coordinates ignored the detected game-window offset.** The backend already returns `state.window.box`, but the app originally scaled positions against the full 1080×2400 display. The v1.2 APK maps card and target positions through the detected box; the 565×1007 fallback remains for frames without an anchor.

## 4. Failed / not verified — stated precisely

- The original model/inference test suite passed. A Termux installer diagnostic typo (`PIL.Image.__module__`) was found during device setup and fixed; its syntax and package-version output were checked. No failing test or skipped test was observed in the original 21-test run.
- **Device testing:** earlier user-provided Xiaomi screenshots confirmed Termux imports, both base models loaded, MediaProjection frames reached inference, and the user separately resolved Accessibility. The v1.4 fresh-launch tap-off behavior and per-frame tap-permission header, updated backend screen classification, OCR/YOLO path, reward recorder, adaptive training, and actual tap dispatch have not been tested on the device. The window-aware mapping still needs user verification; game updates and battery/thermal behavior remain unverified.
- **The shipped policy is degenerate.** Audited with real weights: every tested state selects index **712** and the logits do not move by even `0.0` for elixir 0→10, tower-health and hand one-hot probes — cause: `embed_timestep` (0.80) dwarfs `embed_state` (0.022). Both `rl_agent.pt` and `rl_agent_final.pt` behave identically. The app therefore plays only slot 1 at a fixed position whenever elixir ≥ 3. This is the checkpoint's behaviour, not a loading bug, and it is reported, not hidden.
- **Termux PyTorch varies by package snapshot.** The live Xiaomi/Termux environment reported Python 3.13.13, torch 2.11.0, torchvision 0.27.0, NumPy 2.4.4 and Pillow 12.2.0; imports succeeded. Model loading later succeeded after freeing RAM. The installer now reports actual package versions rather than assuming a fixed ABI.
- YOLO/EasyOCR adapters now invoke the original desktop loading path only under `ROYALERL_FULL_VISION=1`; this mode has not been tested on Termux. Default mode leaves both data sources unavailable. The YOLO checkpoint is a pickled custom object, not a state_dict, and requires the original Torch Hub implementation.

## 5. Unsupported features (explicit)

| Feature | Status | Reason |
| --- | --- | --- |
| Enemy detection | **Optional, unverified** | Connected to the original Torch Hub YOLOv9 loader under `ROYALERL_FULL_VISION=1`; default off; Termux inference has not been tested. |
| Tower OCR / tower health | **Optional, unverified** | Connected to original EasyOCR regions under full-vision mode; dependency/model compatibility and accuracy on device not established. |
| Six-tower state, battle timer | **Partial** | Tower fields can flow from OCR; battle timer OCR is read but not added as a model state dimension, matching the original state vector. Full-vision runtime unverified. |
| Reward-based online learning | **Implemented, gated, unverified** | Original reward terms and CE objective; bounded float32 replay and separate adaptive checkpoint. Starts after 100 tap-authorized transitions if at least 512 MB is free; set `ROYALERL_TRAIN_ON_DEVICE=0` to disable. Ten batch-1 updates per episode by default. No on-device runtime or strength evaluation yet; original CE imitates actions rather than reward-weighted RL. |
| Menu navigation | **Not implemented** | Screen states are classified, but Android does not autonomously tap menu/result controls. |
| Landscape / reskinned UI | **Unverified** | Mapping assumes portrait with the legacy battle anchor visible. |

## 6. Termux quick start

```sh
pkg update && pkg install git python
cd Royale-RL-A-Reinforcement-Learning-Agent/RoyaleRL-Android
bash install_termux.sh          # checks the native Termux package imports
. .venv/bin/activate            # script-created venv shares Termux site packages
python -m backend.server        # 127.0.0.1:8765, loopback only
```

Then install the APK, tap **Enable tap control** (optional), **Start**, and approve the capture prompt.
Full details, including the two Python/PyTorch options, are in `RoyaleRL-Android/README.md`.
