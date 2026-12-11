# RoyaleRL-Android — final verification report

Date: 2026-12-11 · Branch: `arena/b12bad02-royale-rl-a-reinforcement-lear` · Commit: `9c9cfbe`
Runtime used for every measurement below: **CPython 3.13.13, torch 2.9.1+cu128, torchvision 0.24.1+cu128,
`torch.cuda.is_available() == False`**, NumPy 2.3.4, Pillow 11.3.0, x86-64 Linux (built from source in this
sandbox). No model file was modified: `rl_agent.pt` `035dd8dd…ef6d`, `rl_agent_final.pt` `d6102cbb…49e8`,
`hand_classifier_best.pth` `3423e2b0…30bc`, `enemy_boundary_detector.pt` `bc5f05db…630e`.

## 1. Deliverable

| Item | Value |
| --- | --- |
| APK | `RoyaleRL-Android/releases/royalerl-android-debug.apk` |
| Size | 33,831 bytes (0.03 MB) |
| SHA-256 | `ef3b10bdd42bbf838a7b31d1bfb8685981b9321d57c4fcc83185cf44827dec98` |
| Package | `com.royalerl.android` v1.1 (versionCode 2) |
| minSdk / targetSdk | 26 / 36 (Android 16) |
| Signing | debug key `CN=Android Debug`, v1 + v2 + v3, verified with `apksigner verify` |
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
  elixir = `7.0`; action = `play_card, card_slot 1, card 'archers', position [296, 601], raw_index 712`;
  app tap mapping → `(565, 1432)` on the 1080×2400 screen.
- Performance on CPU: **115–145 ms per full cycle (~7–8.7 FPS)**, well above the app's 2 FPS target.

**HTTP bridge (live process on `127.0.0.1:8765`)**
- `GET /health` → 200 `{"ok": true}`; `POST /start` → 200, both models reported loaded, `device: CPU only`, `error: null`.
- `POST /frame` (JPEG) → 200 with state + action; `GET /status` → frames, fps, RAM, policy audit, explicit `enemy_detector: disabled`, `tower_ocr: unavailable`.
- Malformed JPEG → 422 JSON, empty body → 422 JSON, `/stop` → 200 `running: false`, frame after stop → 409.

**Test suite: 21 tests, 21 passed, 0 failed, 0 skipped** (`python -m unittest discover -s tests -v`, ~7 s), re-run after deleting `__pycache__`.

**APK**
- Builds reproducibly from `tools/android/build_apk.sh` with SDK 37 platform + build-tools 36.1.0 + JDK 17; `apksigner verify` passes (v1/v2/v3).
- API audit (`tools/android/resolve_refs.py`): **131 framework references, 0 newer than minSdk 26** (7 benign unresolved: `Image/ImageReader.close`, `TextUtils$SimpleStringSplitter.hasNext/setString`, `CheckBox.isChecked/setChecked`, `LinearLayout.addView(View,LayoutParams)`).

## 3. Findings that changed the code (found by testing, not assumed)

1. **Window detection was broken on real phone resolutions.** The anchors are 565×1007 captures; a 1080-wide screenshot never matched. Detection now runs on a width-normalized copy and the game rectangle is derived from the legacy aspect ratio, so a black navigation strip is no longer squeezed into the reference plane.
2. **The blue/red crown strips cannot bound the window horizontally.** In grayscale the blue template matches the red strip at **0.97**; relying on them cropped the window to `[726, 78, 1078, 705]` and every card became `giant`. They are no longer used.
3. **Elixir reading was mis-scaled.** The templates are native-resolution crops, so scaling the crop by 0.76 broke matching; all 11 now read correctly at native scale.
4. **Two initial test failures were bad expectations in the new tests, not runtime bugs** — proven independently before changing anything: `decode_action(172)` really is `[296, 601]` (ix=5, iy=22 of the 18×30 grid, matching `RoyaleRL/agent.py`), and a 1080×2400 frame must contain reference-scaled cards *plus* an anchor.

## 4. Failed / not verified — stated precisely

- **Nothing in the Python path failed.** There is no failing test and no skipped test.
- **No physical-device verification is possible here**: no emulator, no `adb`, no ARM64 Android userland, no screen to capture. Therefore the following are **unverified**: MediaProjection consent dialog, foreground-service notification, live FPS/error rendering in the UI, Accessibility tap dispatch on a real screen, behaviour after the game updates its UI, and battery/thermal behaviour.
- **The shipped policy is degenerate.** Audited with real weights: every tested state selects index **712** and the logits do not move by even `0.0` for elixir 0→10, tower-health and hand one-hot probes — cause: `embed_timestep` (0.80) dwarfs `embed_state` (0.022). Both `rl_agent.pt` and `rl_agent_final.pt` behave identically. The app therefore plays only slot 1 at a fixed position whenever elixir ≥ 3. This is the checkpoint's behaviour, not a loading bug, and it is reported, not hidden.
- **Termux `python-torch` / `python-torchvision` are not usable with Python 3.13.13.** Termux currently builds them for **Python 3.14.10** (torch 2.15.0, torchvision 0.29.2); a 3.13 interpreter cannot load `libpython3.14` extensions, and pip's manylinux cp313 wheels need glibc + `nvidia-*` CUDA libraries Android lacks. Options: (a) let Termux's packages own Python (3.14.x) and run the backend there — **not executed here**, no ARM64 device; (b) keep 3.13.13 exactly, in which case no PyTorch exists on the device and `/start` fails with an explicit import error, the UI shows it, and no taps are sent.
- `enemy_boundary_detector.pt` stays disabled: it is a pickled YOLO training object (`weights_only=True` → `UnpicklingError`), not a state_dict.
- Tower OCR stays unavailable (the original used EasyOCR).

## 5. Unsupported features (explicit)

| Feature | Status | Reason |
| --- | --- | --- |
| Enemy detection | **Disabled** | `enemy_boundary_detector.pt` is a pickled YOLO object; `enemies` is always `[]`, state fields stay zero, and `/status` says so. |
| Tower OCR / tower health | **Unavailable** | EasyOCR is not Android-ready; `ocr_data` keys stay `None` and are never invented. |
| Six-tower state, battle timer | **Unavailable** | Derived from OCR; flows through as zeros/`None`. |
| Reward-based online learning | **Not run** | Inference-only port; training scripts untouched. |
| Menu navigation | **Not implemented** | The app captures frames while you are already in a battle. |
| Landscape / reskinned UI | **Unverified** | Mapping assumes portrait with the legacy battle anchor visible. |

## 6. Termux quick start

```sh
pkg update && pkg install git python
cd Royale-RL-A-Reinforcement-Learning-Agent/RoyaleRL-Android
bash install_termux.sh          # exits 2 with the exact reason if torch cannot import
. .venv/bin/activate            # (script-created venv; see README for the 3.14 fallback)
python -m backend.server        # 127.0.0.1:8765, loopback only
```

Then install the APK, tap **Enable tap control** (optional), **Start**, and approve the capture prompt.
Full details, including the two Python/PyTorch options, are in `RoyaleRL-Android/README.md`.
