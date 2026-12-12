package com.royalerl.android;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.media.projection.MediaProjectionManager;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.Settings;
import android.text.method.ScrollingMovementMethod;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.text.SimpleDateFormat;
import java.util.ArrayDeque;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Single-activity control panel.
 *
 * Responsibilities:
 *  - request the per-session MediaProjection grant (the only capture permission
 *    Android allows for third-party screen capture),
 *  - ask the Termux backend to load the original checkpoints on CPU,
 *  - start/stop {@link CaptureService},
 *  - show live model/load status, FPS, frame latency, error text and a log.
 *
 * The UI is built in code so the app has exactly one dependency: the Android
 * framework. That keeps it buildable with aapt2 + kotlinc + d8 only.
 */
public class MainActivity extends Activity {

    static final int DEFAULT_PORT = 8765;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private final AtomicBoolean polling = new AtomicBoolean(false);
    private final AtomicBoolean starting = new AtomicBoolean(false);
    private final ArrayDeque<String> logLines = new ArrayDeque<>();

    private TextView modelView, deviceView, captureView, fpsView, decisionView, errorView, logView, backendView;
    private EditText portInput;
    private CheckBox autoTap;

    private volatile boolean captureGranted = false;
    private volatile boolean serviceRunning = false;

    private static MainActivity current;

    private final android.app.Activity resultActivity = this;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(buildUi());
        SharedPreferences prefs = getSharedPreferences("royalerl", MODE_PRIVATE);
        int port = prefs.getInt("port", DEFAULT_PORT);
        portInput.setText(String.valueOf(port));
        // Require a fresh, explicit opt-in each launch; legacy saved preferences
        // must never silently re-enable taps while the user is validating parity.
        autoTap.setChecked(false);
        prefs.edit().putBoolean("auto_tap", false).apply();
        log("Ready. Backend target: http://127.0.0.1:" + port);
        log("Tap Start to grant screen capture and load the original models.");
        startPolling();
    }

    // ------------------------------------------------------------------- UI ---

    private View buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(18), dp(24), dp(18), dp(12));
        root.setBackgroundColor(0xFFF3F7F4);

        TextView title = new TextView(this);
        title.setText("RoyaleRL Android");
        title.setTextSize(24f);
        title.setTextColor(0xFF10382A);
        root.addView(title, matchWrap());

        TextView subtitle = new TextView(this);
        subtitle.setText("Original checkpoints · strict CPU load · MediaProjection capture");
        subtitle.setTextSize(12f);
        subtitle.setTextColor(0xFF4A5A52);
        subtitle.setPadding(0, dp(2), 0, dp(14));
        root.addView(subtitle, matchWrap());

        backendView = statusLine("Backend: checking Termux server…");
        modelView = statusLine("Models: not loaded");
        deviceView = statusLine("Inference: CPU only");
        captureView = statusLine("Screen capture: permission not granted");
        fpsView = statusLine("FPS: —   frame: —");
        decisionView = statusLine("Decision: waiting for first frame");
        errorView = statusLine("Last error: none");
        errorView.setTextColor(0xFF9B1C1C);
        root.addView(backendView, matchWrap());
        root.addView(modelView, matchWrap());
        root.addView(deviceView, matchWrap());
        root.addView(captureView, matchWrap());
        root.addView(fpsView, matchWrap());
        root.addView(decisionView, matchWrap());
        root.addView(errorView, matchWrap());

        LinearLayout portRow = new LinearLayout(this);
        portRow.setOrientation(LinearLayout.HORIZONTAL);
        portRow.setPadding(0, dp(10), 0, dp(4));
        portRow.setGravity(Gravity.CENTER_VERTICAL);
        TextView portLabel = new TextView(this);
        portLabel.setText("Backend port");
        portLabel.setTextSize(13f);
        portRow.addView(portLabel, wrapWrap());
        portInput = new EditText(this);
        portInput.setInputType(android.text.InputType.TYPE_CLASS_NUMBER);
        portInput.setTextSize(13f);
        portInput.setSingleLine(true);
        LinearLayout.LayoutParams portParams = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        portParams.leftMargin = dp(10);
        portRow.addView(portInput, portParams);
        root.addView(portRow, matchWrap());

        autoTap = new CheckBox(this);
        autoTap.setText("Send taps with the Accessibility service");
        autoTap.setTextSize(13f);
        autoTap.setOnCheckedChangeListener((button, checked) ->
            getSharedPreferences("royalerl", MODE_PRIVATE).edit()
                .putBoolean("auto_tap", checked).apply());
        root.addView(autoTap, matchWrap());

        LinearLayout buttons = new LinearLayout(this);
        buttons.setOrientation(LinearLayout.HORIZONTAL);
        buttons.setPadding(0, dp(8), 0, dp(6));
        Button start = new Button(this);
        start.setText("Start");
        start.setOnClickListener(v -> requestStart());
        Button stop = new Button(this);
        stop.setText("Stop");
        stop.setOnClickListener(v -> requestStop());
        LinearLayout.LayoutParams half = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        LinearLayout.LayoutParams half2 = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        half2.leftMargin = dp(8);
        buttons.addView(start, half);
        buttons.addView(stop, half2);
        root.addView(buttons, matchWrap());

        LinearLayout tools = new LinearLayout(this);
        tools.setOrientation(LinearLayout.HORIZONTAL);
        Button accessibility = new Button(this);
        accessibility.setText("Accessibility settings");
        accessibility.setTextSize(11f);
        accessibility.setOnClickListener(v -> {
            try {
                startActivity(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS));
            } catch (Exception e) {
                log("Cannot open Accessibility settings: " + e.getMessage());
            }
        });
        Button check = new Button(this);
        check.setText("Check backend");
        check.setTextSize(11f);
        check.setOnClickListener(v -> io.execute(this::probeBackendOnce));
        tools.addView(accessibility, half);
        tools.addView(check, half2);
        root.addView(tools, matchWrap());

        TextView logTitle = new TextView(this);
        logTitle.setText("Log");
        logTitle.setTextSize(14f);
        logTitle.setPadding(0, dp(12), 0, dp(4));
        root.addView(logTitle, matchWrap());

        logView = new TextView(this);
        logView.setTextSize(11f);
        logView.setTextColor(0xFF22322A);
        logView.setPadding(dp(6), dp(6), dp(6), dp(6));
        logView.setVerticalScrollBarEnabled(true);
        logView.setMovementMethod(new ScrollingMovementMethod());
        logView.setText("…");
        ScrollView scroll = new ScrollView(this);
        scroll.addView(logView);
        root.addView(scroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        return root;
    }

    private TextView statusLine(String text) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextSize(13f);
        view.setTextColor(0xFF23342C);
        view.setPadding(0, dp(2), 0, dp(2));
        return view;
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private LinearLayout.LayoutParams matchWrap() {
        return new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    private LinearLayout.LayoutParams wrapWrap() {
        return new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    // --------------------------------------------------------------- actions --

    private int backendPort() {
        try {
            int port = Integer.parseInt(portInput.getText().toString().trim());
            if (port > 1024 && port < 65536) return port;
        } catch (Exception ignored) { }
        return DEFAULT_PORT;
    }

    private void requestStart() {
        if (serviceRunning || starting.get()) {
            log("Already starting or running.");
            return;
        }
        int port = backendPort();
        getSharedPreferences("royalerl", MODE_PRIVATE).edit()
            .putInt("port", port)
            .putBoolean("auto_tap", autoTap.isChecked())
            .apply();
        starting.set(true);
        errorView.setText("Last error: none");
        captureView.setText("Screen capture: waiting for Android consent dialog");
        MediaProjectionManager manager = (MediaProjectionManager) getSystemService(MEDIA_PROJECTION_SERVICE);
        if (manager == null) {
            starting.set(false);
            setError("MediaProjection service unavailable");
            return;
        }
        try {
            resultActivity.startActivityForResult(manager.createScreenCaptureIntent(), REQ_CAPTURE);
        } catch (Exception e) {
            starting.set(false);
            setError("Cannot open capture consent dialog: " + e.getMessage());
        }
    }

    private static final int REQ_CAPTURE = 2001;

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ_CAPTURE) return;
        if (resultCode != RESULT_OK || data == null) {
            starting.set(false);
            captureGranted = false;
            captureView.setText("Screen capture: permission denied");
            log("Screen capture consent was denied.");
            return;
        }
        captureGranted = true;
        captureView.setText("Screen capture: permission granted");
        log("Screen capture consent granted; starting Termux models.");
        io.execute(() -> beginWithGrant(resultCode, data));
    }

    private void beginWithGrant(int resultCode, Intent data) {
        int port = backendPort();
        try {
            String body = Backend.post(port, "/start", 240_000);
            org.json.JSONObject json = new org.json.JSONObject(body);
            if (!json.optBoolean("running", false)) {
                throw new IllegalStateException(json.optString("error", "backend did not start"));
            }
            ui.post(() -> {
                log("Backend loaded the original models on CPU.");
                startCaptureService(resultCode, data, port);
            });
        } catch (Exception e) {
            starting.set(false);
            captureGranted = false;
            String message = e.toString();
            ui.post(() -> {
                captureView.setText("Screen capture: granted, inference not started");
                setError(message);
                log("Start failed: " + message);
                log("Is `python -m backend.server` running in Termux on port " + port + "?");
            });
        }
    }

    private void startCaptureService(int resultCode, Intent data, int port) {
        Intent intent = new Intent(this, CaptureService.class);
        intent.putExtra(CaptureService.EXTRA_RESULT_CODE, resultCode);
        intent.putExtra(CaptureService.EXTRA_RESULT_DATA, data);
        intent.putExtra(CaptureService.EXTRA_PORT, port);
        intent.putExtra(CaptureService.EXTRA_ALLOW_TAP, autoTap.isChecked());
        try {
            startForegroundService(intent);
            serviceRunning = true;
            starting.set(false);
            captureView.setText("Screen capture: MediaProjection active");
            log("Capture service started (target ≈" + CaptureService.TARGET_FPS + " FPS).");
        } catch (Exception e) {
            serviceRunning = false;
            starting.set(false);
            setError("Cannot start capture service: " + e.getMessage());
        }
    }

    private void requestStop() {
        starting.set(false);
        serviceRunning = false;
        captureGranted = false;
        try {
            stopService(new Intent(this, CaptureService.class));
        } catch (Exception ignored) { }
        captureView.setText("Screen capture: stopped");
        log("Capture stopped.");
        int port = backendPort();
        io.execute(() -> {
            try {
                Backend.post(port, "/stop", 5_000);
            } catch (Exception e) {
                log("Backend stop: " + e.getMessage());
            }
        });
    }

    // --------------------------------------------------------------- polling --

    private void startPolling() {
        if (!polling.compareAndSet(false, true)) return;
        ui.post(pollRunnable);
    }

    private final Runnable pollRunnable = new Runnable() {
        @Override public void run() {
            final int port = backendPort();
            io.execute(() -> {
                try {
                    String body = Backend.get(port, "/status", 3_000);
                    org.json.JSONObject json = new org.json.JSONObject(body);
                    final Status status = Status.from(json);
                    ui.post(() -> renderStatus(status));
                } catch (Exception e) {
                    ui.post(() -> renderOffline(e));
                } finally {
                    ui.postDelayed(pollRunnable, 1500);
                }
            });
        }
    };

    private void probeBackendOnce() {
        int port = backendPort();
        try {
            String body = Backend.get(port, "/health", 3_000);
            log("Backend reachable: " + body);
        } catch (Exception e) {
            log("Backend unreachable on port " + port + ": " + e);
        }
    }

    private void renderStatus(Status status) {
        backendView.setText("Backend: online (port " + backendPort() + ")");
        modelView.setText("Models: " + status.rlModel + " | " + status.cardModel);
        deviceView.setText("Inference: " + status.device + " · RSS " + status.memoryMb + " MB · free " + status.freeRamMb + " MB"
            + (status.running ? " · RUNNING" : " · stopped"));
        String capture = status.capture;
        if (captureGranted && serviceRunning) capture = "MediaProjection active (frames flowing)";
        captureView.setText("Screen capture: " + capture);
        fpsView.setText("FPS: " + status.fps + "   frame: " + status.lastFrameAgeSec + "s ago"
            + "   taps: " + TapAccessibilityService.describeState(this));
        decisionView.setText(status.decisionSummary);
        if (status.error == null || status.error.isEmpty() || "null".equals(status.error)) {
            errorView.setText("Last error: none");
        } else {
            errorView.setText("Last error: " + status.error);
        }
    }

    private void renderOffline(Exception e) {
        backendView.setText("Backend: offline (start `python -m backend.server` in Termux)");
        modelView.setText("Models: unknown (backend offline)");
        deviceView.setText("Inference: CPU only");
        if (captureGranted && serviceRunning) {
            captureView.setText("Screen capture: active, but backend unreachable");
        }
        fpsView.setText("FPS: —   frame: —   taps: " + TapAccessibilityService.describeState(this));
        setError(e.getClass().getSimpleName() + ": " + e.getMessage());
    }

    private void setError(String message) {
        errorView.setText("Last error: " + message);
    }

    // ------------------------------------------------------------------ log ---

    void appendLog(String message) {
        String line = new SimpleDateFormat("HH:mm:ss", Locale.US).format(new Date()) + "  " + message;
        runOnUiThread(() -> {
            logLines.addLast(line);
            while (logLines.size() > 200) logLines.removeFirst();
            if (logView != null) logView.setText(String.join("\n", logLines));
        });
    }

    private void log(String message) {
        appendLog(message);
    }

    // --------------------------------------------------------- service bridge --

    static void serviceStopped(String reason) {
        MainActivity activity = current;
        if (activity == null) return;
        activity.ui.post(() -> {
            activity.serviceRunning = false;
            activity.captureGranted = false;
            activity.captureView.setText("Screen capture: stopped");
            activity.appendLog(reason);
        });
    }

    static MainActivity instance() {
        return current;
    }

    @Override protected void onStart() { super.onStart(); current = this; }
    @Override protected void onStop() { if (current == this) current = null; super.onStop(); }

    @Override
    protected void onDestroy() {
        ui.removeCallbacksAndMessages(null);
        polling.set(false);
        io.shutdownNow();
        super.onDestroy();
    }
}
