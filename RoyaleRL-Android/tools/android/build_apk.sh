#!/usr/bin/env bash
# Build a signed debug APK for RoyaleRL-Android without Gradle.
#
# The app intentionally depends on nothing outside the Android framework, so the
# whole build is: aapt2 (resources) -> javac (bytecode) -> d8 (dex)
# -> zipalign -> apksigner. Any machine with an Android SDK and a JDK 17 can run
# this, including machines with no access to dl.google.com, Maven Central, or the
# Gradle Plugin Portal.
#
#   ./build_apk.sh                       # uses $ANDROID_HOME / $ANDROID_SDK_ROOT / sdk.dir
#   ANDROID_SDK=/path/to/sdk JDK=/path/to/jdk ./build_apk.sh
#
# Output: <repo>/RoyaleRL-Android/build/outputs/apk/debug/app-debug.apk
#
# The build never downloads anything and never touches the original model files.
set -Eeuo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"          # RoyaleRL-Android
SRC="$APP_DIR/android/app/src/main"
OUT_ROOT="$APP_DIR/build"
BUILD="$OUT_ROOT/apk-toolchain"
DIST="$OUT_ROOT/outputs/apk/debug"

log()  { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[!]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[x]\033[0m %s\n' "$*" >&2; exit 1; }

need_file() { [[ -f "$1" ]] || die "missing: $1"; }

# ---------------------------------------------------------------- toolchain ---
if [[ -z "${ANDROID_SDK:-}" ]]; then
  for candidate in "${ANDROID_SDK_ROOT:-}" "${ANDROID_HOME:-}" /opt/android-sdk /usr/lib/android-sdk "$HOME/Android/Sdk"; do
    [[ -n "$candidate" && -d "$candidate/build-tools" ]] && ANDROID_SDK="$candidate" && break
  done
fi
[[ -n "${ANDROID_SDK:-}" && -d "$ANDROID_SDK" ]] || die "Android SDK not found. Set ANDROID_SDK=/path/to/sdk."
ANDROID_SDK="$(cd "$ANDROID_SDK" && pwd)"

pick_version_dir() {  # newest directory by version sort
  local base="$1"; shift
  local pattern="$1"
  local found
  found="$(find "$base" -maxdepth 1 -name "$pattern" -type d 2>/dev/null | sort -V | tail -1)"
  [[ -n "$found" ]] || return 1
  printf '%s\n' "$found"
}

BUILD_TOOLS="${BUILD_TOOLS:-$(pick_version_dir "$ANDROID_SDK/build-tools" '*')}" || die "no build-tools in $ANDROID_SDK"
# Prefer the API 36 platform; Gradle-less builds do not need the newest one.
if [[ -z "${PLATFORM:-}" ]]; then
  for candidate in "$ANDROID_SDK/platforms/android-36" "$ANDROID_SDK/platforms/android-36.0"; do
    [[ -d "$candidate" ]] && PLATFORM="$candidate" && break
  done
fi
[[ -n "${PLATFORM:-}" && -d "$PLATFORM" ]] || PLATFORM="$(pick_version_dir "$ANDROID_SDK/platforms" 'android-*')" || die "no platform in $ANDROID_SDK"
ANDROID_JAR="$PLATFORM/android.jar"
need_file "$ANDROID_JAR"
AAPT2="$BUILD_TOOLS/aapt2"; need_file "$AAPT2"
ZIPALIGN="$BUILD_TOOLS/zipalign"; need_file "$ZIPALIGN"
D8_JAR="$BUILD_TOOLS/lib/d8.jar"; need_file "$D8_JAR"
APKSIGNER_JAR="$BUILD_TOOLS/lib/apksigner.jar"; need_file "$APKSIGNER_JAR"

if [[ -n "${JDK:-${JAVA_HOME:-}}" ]]; then
  JAVA="$JDK/bin/java"; JAVAC="$JDK/bin/javac"; KEYTOOL="$JDK/bin/keytool"
else
  JAVA="$(command -v java)"; JAVAC="$(command -v javac)"; KEYTOOL="$(command -v keytool)"
fi
need_file "$JAVA"; need_file "$JAVAC"; need_file "$KEYTOOL"


log "SDK          $ANDROID_SDK"
log "build-tools  $BUILD_TOOLS"
log "platform     $PLATFORM"
log "JDK          $("$JAVA" -version 2>&1 | head -1)"

MIN_SDK=26
TARGET_SDK=36
VERSION_CODE=6
VERSION_NAME="1.5"

# --------------------------------------------------------------- clean build --
rm -rf "$BUILD"
mkdir -p "$BUILD"/{res,gen,classes,dex,apk}
mkdir -p "$DIST"

# ------------------------------------------------------------ 1. resources ----
log "compiling resources (aapt2)"
"$AAPT2" compile --dir "$SRC/res" -o "$BUILD/res/res.zip"
"$AAPT2" link \
  -o "$BUILD/apk/resources.apk" \
  -I "$ANDROID_JAR" \
  --manifest "$SRC/AndroidManifest.xml" \
  --java "$BUILD/gen" \
  --min-sdk-version "$MIN_SDK" \
  --target-sdk-version "$TARGET_SDK" \
  --version-code "$VERSION_CODE" \
  --version-name "$VERSION_NAME" \
  --auto-add-overlay \
  "$BUILD/res/res.zip"

# --------------------------------------------------------- 2. Java sources ----
log "compiling Java sources (javac)"
find "$SRC/java" -name '*.java' > "$BUILD/java-sources.txt"
# --release 17 keeps the class-file version at 61 (required by d8 for API 26+)
# while restricting javac to the Android platform types, not the host JDK.
"$JAVAC" --release 17 -Xlint:-options -encoding UTF-8 \
  -classpath "$ANDROID_JAR:$BUILD/gen" \
  -d "$BUILD/classes" \
  "@$BUILD/java-sources.txt" $(find "$BUILD/gen" -name '*.java')

# ---------------------------------------------------------------- 4. dex ------
log "dexing with d8"
find "$BUILD/classes" -name '*.class' > "$BUILD/class-files.txt"
"$JAVA" -Xmx2g -cp "$D8_JAR" com.android.tools.r8.D8 \
  --release \
  --min-api "$MIN_SDK" \
  --lib "$ANDROID_JAR" \
  --output "$BUILD/dex" \
  @"$BUILD/class-files.txt"
need_file "$BUILD/dex/classes.dex"

# -------------------------------------------------------------- 5. package ----
log "packaging APK"
UNSIGNED="$BUILD/apk/app-unsigned.apk"
cp "$BUILD/apk/resources.apk" "$UNSIGNED"
( cd "$BUILD/dex" && zip -q -X "$UNSIGNED" classes.dex )

ALIGNED="$BUILD/apk/app-aligned.apk"
"$ZIPALIGN" -f -p 4 "$UNSIGNED" "$ALIGNED"

# --------------------------------------------------------------- 6. signing ---
# A real debug keystore (not a placeholder). It is created once per checkout and
# is never used for release builds.
KEYSTORE="${ROYALERL_DEBUG_KEYSTORE:-$APP_DIR/android/debug.keystore}"
if [[ ! -f "$KEYSTORE" ]]; then
  log "creating debug keystore"
  mkdir -p "$(dirname "$KEYSTORE")"
  "$KEYTOOL" -genkeypair -v \
    -keystore "$KEYSTORE" \
    -storepass android -keypass android \
    -alias androiddebugkey \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
fi

FINAL="$DIST/app-debug.apk"
log "signing APK"
rm -f "$FINAL"
"$JAVA" -jar "$APKSIGNER_JAR" sign \
  --ks "$KEYSTORE" --ks-pass pass:android --key-pass pass:android \
  --ks-key-alias androiddebugkey \
  --min-sdk-version "$MIN_SDK" \
  --out "$FINAL" "$ALIGNED"

log "verifying signature"
"$JAVA" -jar "$APKSIGNER_JAR" verify --verbose --print-certs --min-sdk-version "$MIN_SDK" "$FINAL" \
  | sed 's/^/    /'

log "APK: $FINAL"
( cd "$(dirname "$FINAL")" && sha256sum "$(basename "$FINAL")" | sed 's/^/    sha256 /' )
ls -l "$FINAL" | awk '{printf "    size %.2f MB\n", $5/1048576}'
