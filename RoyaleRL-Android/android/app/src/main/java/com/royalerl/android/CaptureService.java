package com.royalerl.android;

import android.accessibilityservice.AccessibilityService;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.PixelFormat;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.util.DisplayMetrics;
import android.util.Log;
import android.view.WindowManager;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;

/**
 * Captures the display with MediaProjection and posts JPEG frames to the local
 * Termux backend. Nothing leaves the device: the target is 127.0.0.1.
 *
 * Android 14+ (and therefore 16) requires a foreground service with
 * foregroundServiceType=mediaProjection to be running before the projection is
 * used, so startForeground() happens first in onStartCommand().
 */
public class CaptureService extends Service {

    static final String EXTRA_RESULT_CODE = "projection_result_code";
    static final String EXTRA_RESULT_DATA = "projection_result_data";
    static final String EXTRA_PORT = "backend_port";
    static final String EXTRA_ALLOW_TAP = "allow_tap";
    static final int TARGET_FPS = 2;

    private static final String TAG = "RoyaleRL-Capture";
    private static final String CHANNEL_ID = "royalerl_capture";
    private static final int NOTIFICATION_ID = 711;
    private static final long FRAME_INTERVAL_MS = 500L;
    private static final int READ_TIMEOUT_MS = 60_000;
    private static final int JPEG_QUALITY = 80;
    private static final long TAP_GAP_MS = 400L;
    private static final double REFERENCE_WIDTH = 565.0;
    private static final double REFERENCE_HEIGHT = 1007.0;

    /** Same slots as config.CARD_OFFSETS_WITH_SIZE in RoyaleRL/config.py. */
    private static final int[][] CARD_BOXES = {
        {130, 837, 93, 120},
        {235, 837, 94, 119},
        {342, 838, 93, 118},
        {447, 836, 95, 120},
    };

    private MediaProjection projection;
    private MediaProjection.Callback projectionCallback;
    private VirtualDisplay virtualDisplay;
    private ImageReader imageReader;
    private HandlerThread worker;
    private Handler workerHandler;

    private volatile boolean stopped;
    private volatile int port = MainActivity.DEFAULT_PORT;
    private volatile boolean allowTap;
    private volatile String lastActionTapResult = "none";
    private volatile long lastSentAt;
    private volatile long framesSent;
    private volatile long frameErrors;
    private String lastNoActionSignature = "";
    private long lastNoActionLoggedAt;

    @Override public IBinder onBind(Intent intent) { return null; }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent == null) {
            stopSelf();
            return START_NOT_STICKY;
        }
        createNotificationChannel();
        Notification notification = new Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("RoyaleRL capture running")
            .setContentText("Frames go to the local Termux server (127.0.0.1)")
            .setSmallIcon(android.R.drawable.ic_menu_view)
            .setOngoing(true)
            .build();
        startForeground(NOTIFICATION_ID, notification);

        if (projection != null) {
            log("Capture already running; ignoring duplicate start");
            return START_NOT_STICKY;
        }

        port = intent.getIntExtra(EXTRA_PORT, MainActivity.DEFAULT_PORT);
        allowTap = intent.getBooleanExtra(EXTRA_ALLOW_TAP, false);
        lastActionTapResult = "none";
        int resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, 0);
        // The single-argument overload is deprecated on API 33+ but still returns
        // the value, and it is the only variant that exists on minSdk 26. Using it
        // keeps the dex free of any framework reference newer than minSdk.
        @SuppressWarnings("deprecation")
        Intent token = intent.getParcelableExtra(EXTRA_RESULT_DATA);
        if (token == null) {
            log("MediaProjection token missing from intent");
            stopSelf();
            return START_NOT_STICKY;
        }
        try {
            startCapture(resultCode, token);
        } catch (Exception e) {
            MainActivity.serviceStopped("Capture service failed: " + e);
            stopSelf();
        }
        return START_NOT_STICKY;
    }

    private void startCapture(int resultCode, Intent token) throws Exception {
        MediaProjectionManager manager = (MediaProjectionManager) getSystemService(Context.MEDIA_PROJECTION_SERVICE);
        if (manager == null) throw new IllegalStateException("MediaProjectionManager unavailable");
        MediaProjection created = manager.getMediaProjection(resultCode, token);
        if (created == null) throw new IllegalStateException("MediaProjection grant could not be used");
        projection = created;

        DisplayMetrics metrics = new DisplayMetrics();
        WindowManager windowManager = (WindowManager) getSystemService(Context.WINDOW_SERVICE);
        if (windowManager == null || windowManager.getDefaultDisplay() == null) {
            throw new IllegalStateException("No display to capture");
        }
        windowManager.getDefaultDisplay().getRealMetrics(metrics);
        final int width = metrics.widthPixels;
        final int height = metrics.heightPixels;

        worker = new HandlerThread("RoyaleRL-frames");
        worker.start();
        workerHandler = new Handler(worker.getLooper());

        imageReader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2);
        imageReader.setOnImageAvailableListener(reader -> onImageAvailable(reader), workerHandler);

        projectionCallback = new MediaProjection.Callback() {
            @Override public void onStop() {
                MainActivity.serviceStopped("MediaProjection stopped by Android or the user");
                stopSelf();
            }
        };
        created.registerCallback(projectionCallback, workerHandler);

        virtualDisplay = created.createVirtualDisplay(
            "RoyaleRL-capture", width, height, metrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader.getSurface(), null, workerHandler);
        if (virtualDisplay == null) throw new IllegalStateException("Could not create the virtual display");

        log("MediaProjection active at " + width + "x" + height
            + "; target " + TARGET_FPS + " FPS, port " + port + ", taps=" + allowTap);
    }

    private void onImageAvailable(ImageReader reader) {
        Image acquired = null;
        Bitmap padded = null;
        Bitmap frame = null;
        try {
            acquired = reader.acquireLatestImage();
            if (acquired == null) return;
            long now = System.currentTimeMillis();
            if (now - lastSentAt < FRAME_INTERVAL_MS || stopped) return;
            lastSentAt = now;

            Image.Plane plane = acquired.getPlanes()[0];
            int pixelStride = plane.getPixelStride();
            int paddedWidth = plane.getRowStride() / pixelStride;
            padded = Bitmap.createBitmap(paddedWidth, acquired.getHeight(), Bitmap.Config.ARGB_8888);
            padded.copyPixelsFromBuffer(plane.getBuffer());
            frame = paddedWidth == acquired.getWidth()
                ? padded
                : Bitmap.createBitmap(padded, 0, 0, acquired.getWidth(), acquired.getHeight());

            ByteArrayOutputStream out = new ByteArrayOutputStream();
            frame.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out);
            byte[] jpeg = out.toByteArray();

            long startedAt = System.currentTimeMillis();
            // Read the explicit opt-in on every frame: enabling/disabling taps in
            // the control panel takes effect immediately, without a service restart.
            allowTap = getSharedPreferences("royalerl", MODE_PRIVATE)
                .getBoolean("auto_tap", false);
            boolean accessibilityReady = TapAccessibilityService.isReady();
            boolean tapAllowed = allowTap && accessibilityReady;
            byte[] body = Backend.postFrame(
                port, jpeg, READ_TIMEOUT_MS, tapAllowed, lastActionTapResult);
            long latency = System.currentTimeMillis() - startedAt;
            framesSent++;
            JSONObject response = new JSONObject(new String(body, "UTF-8"));
            logcat("frame_ok fps=" + response.optDouble("fps", 0.0) + " latencyMs=" + latency);

            JSONObject state = response.optJSONObject("state");
            JSONObject window = state == null ? null : state.optJSONObject("window");
            JSONArray windowBox = window == null ? null : window.optJSONArray("box");
            JSONObject action = response.optJSONObject("action");
            if (action != null) {
                log("Decision: card=" + action.optString("card", "?")
                    + " slot=" + action.optInt("card_slot", -1)
                    + " grid=" + action.optInt("grid_index", -1)
                    + " elixir=" + action.optDouble("elixir", 0.0)
                    + " reason=" + action.optString("policy_reason",
                        action.optString("fallback", "model_action")));
                if (tapAllowed) {
                    lastActionTapResult = "pending";
                    performAction(action, acquired.getWidth(), acquired.getHeight(), windowBox);
                } else if (!allowTap) {
                    log("Tap suppressed: the in-app automatic-tap switch is off");
                } else if (!accessibilityReady) {
                    log(TapAccessibilityService.isEnabledInSettings(this)
                        ? "Tap suppressed: Accessibility is enabled in Settings but its service is not connected"
                        : "Tap suppressed: RoyaleRL Accessibility is not enabled in Android Settings");
                }
            } else if (state != null) {
                logNoAction(state);
            }
        } catch (Exception e) {
            frameErrors++;
            logcat("frame_error " + e);
            log("Frame/inference error: " + e.getMessage());
        } finally {
            if (frame != null && frame != padded && !frame.isRecycled()) frame.recycle();
            if (padded != null && !padded.isRecycled()) padded.recycle();
            if (acquired != null) acquired.close();
        }
    }

    /** Surface why inference did not return a move instead of silently idling. */
    private void logNoAction(JSONObject state) {
        JSONObject diagnostics = state.optJSONObject("decision_diagnostics");
        String status = diagnostics == null
            ? state.optString("decision_status", "unknown")
            : diagnostics.optString("status", "unknown");
        String reason = diagnostics == null
            ? "no diagnostics from backend"
            : diagnostics.optString("reason", "unspecified");
        String hand = String.valueOf(state.optJSONArray("hand"));
        String confidence = String.valueOf(state.optJSONArray("card_confidence"));
        String anchor = String.valueOf(state.optJSONObject("screen_anchor"));
        String signature = status + "|" + reason + "|" + hand + "|"
            + (int) Math.floor(state.optDouble("elixir", 0.0));
        long now = System.currentTimeMillis();
        if (!signature.equals(lastNoActionSignature) || now - lastNoActionLoggedAt >= 10_000L) {
            lastNoActionSignature = signature;
            lastNoActionLoggedAt = now;
            log("No card action: " + status + " — " + reason
                + "; screen=" + state.optString("screen", "unknown")
                + "; hand=" + hand + "; confidence=" + confidence
                + "; elixir=" + state.optDouble("elixir", 0.0)
                + "; anchor=" + anchor);
        }
    }

    /** Map legacy reference coordinates through the detected game window, if available. */
    private int[] mapReferencePoint(double x, double y, int screenWidth, int screenHeight,
                                    JSONArray windowBox) {
        if (windowBox != null && windowBox.length() >= 4
            && !windowBox.isNull(0) && !windowBox.isNull(1)
            && !windowBox.isNull(2) && !windowBox.isNull(3)) {
            int left = windowBox.optInt(0, -1);
            int top = windowBox.optInt(1, -1);
            int right = windowBox.optInt(2, -1);
            int bottom = windowBox.optInt(3, -1);
            if (left >= 0 && top >= 0 && right > left && bottom > top
                && right <= screenWidth && bottom <= screenHeight) {
                return new int[] {
                    (int) Math.round(left + x * (right - left) / REFERENCE_WIDTH),
                    (int) Math.round(top + y * (bottom - top) / REFERENCE_HEIGHT)
                };
            }
        }
        // No anchor was found: keep the established full-screen fallback mapping.
        return new int[] {
            (int) Math.round(x * screenWidth / REFERENCE_WIDTH),
            (int) Math.round(y * screenHeight / REFERENCE_HEIGHT)
        };
    }

    private void performAction(JSONObject action, int screenWidth, int screenHeight,
                               JSONArray windowBox) {
        int slot = action.optInt("card_slot", -1);
        JSONArray position = action.optJSONArray("position");
        if (slot < 0 || slot > 3 || position == null || position.length() < 2) {
            log("Tap skipped: backend action had no usable slot/position");
            lastActionTapResult = "failed";
            return;
        }
        if (!TapAccessibilityService.isReady()) {
            log("Decision not tapped: enable the RoyaleRL tap Accessibility service");
            lastActionTapResult = "failed";
            return;
        }
        int[] card = CARD_BOXES[slot];
        int[] cardCenter = mapReferencePoint(card[0] + card[2] / 2.0,
            card[1] + card[3] / 2.0, screenWidth, screenHeight, windowBox);
        int[] target = mapReferencePoint(position.optDouble(0, -1), position.optDouble(1, -1),
            screenWidth, screenHeight, windowBox);
        int cardX = cardCenter[0];
        int cardY = cardCenter[1];
        int targetX = target[0];
        int targetY = target[1];
        if (cardX < 0 || cardX >= screenWidth || cardY < 0 || cardY >= screenHeight
            || targetX < 0 || targetX >= screenWidth || targetY < 0 || targetY >= screenHeight) {
            log("Tap refused: coordinates outside the captured screen");
            lastActionTapResult = "failed";
            return;
        }

        log("Sending card tap slot=" + slot + " at (" + cardX + "," + cardY
            + "); placement target (" + targetX + "," + targetY + ")");
        boolean accepted = TapAccessibilityService.tap(cardX, cardY,
            new AccessibilityService.GestureResultCallback() {
                @Override public void onCompleted(android.accessibilityservice.GestureDescription gesture) {
                    new Handler(getMainLooper()).postDelayed(() -> {
                        if (stopped) {
                            lastActionTapResult = "failed";
                            return;
                        }
                        if (!getSharedPreferences("royalerl", MODE_PRIVATE)
                                .getBoolean("auto_tap", false)) {
                            lastActionTapResult = "not_permitted";
                            log("Placement tap cancelled because automatic taps were switched off");
                            return;
                        }
                        if (!TapAccessibilityService.isReady()) {
                            lastActionTapResult = "failed";
                            log("Placement tap cancelled because Accessibility disconnected");
                            return;
                        }
                        log("Card tap completed; sending placement tap to (" + targetX + "," + targetY + ")");
                        boolean targetAccepted = TapAccessibilityService.tap(targetX, targetY,
                            new AccessibilityService.GestureResultCallback() {
                                @Override public void onCompleted(android.accessibilityservice.GestureDescription placed) {
                                    lastActionTapResult = "success";
                                    log("Card and placement gestures completed");
                                }
                                @Override public void onCancelled(android.accessibilityservice.GestureDescription placed) {
                                    lastActionTapResult = "failed";
                                    log("Placement gesture was cancelled");
                                }
                            });
                        if (!targetAccepted) {
                            lastActionTapResult = "failed";
                            log("Placement tap dispatch failed");
                        } else {
                            log("Placement tap dispatched; awaiting Android gesture result");
                        }
                    }, TAP_GAP_MS);
                }
                @Override public void onCancelled(android.accessibilityservice.GestureDescription gesture) {
                    lastActionTapResult = "failed";
                    log("Card gesture was cancelled");
                }
            });
        if (!accepted) {
            lastActionTapResult = "failed";
            log("Card tap dispatch failed");
        } else {
            log("Card tap dispatched; waiting before placement");
        }
    }

    private void logcat(String message) {
        // High-frequency lines go to logcat only so the on-screen log stays readable.
        Log.d(TAG, message);
    }

    private void log(String message) {
        Log.i(TAG, message);
        MainActivity activity = MainActivity.instance();
        if (activity != null) activity.appendLog(message);
    }

    @Override
    public void onDestroy() {
        stopped = true;
        log("Capture stopping: frames=" + framesSent + " errors=" + frameErrors);
        if (virtualDisplay != null) { virtualDisplay.release(); virtualDisplay = null; }
        if (imageReader != null) {
            imageReader.setOnImageAvailableListener(null, null);
            imageReader.close();
            imageReader = null;
        }
        if (projection != null) {
            if (projectionCallback != null) {
                try { projection.unregisterCallback(projectionCallback); } catch (Exception ignored) { }
            }
            try { projection.stop(); } catch (Exception ignored) { }
        }
        projectionCallback = null;
        projection = null;
        if (worker != null) { worker.quitSafely(); worker = null; }
        workerHandler = null;
        super.onDestroy();
    }

    private void createNotificationChannel() {
        NotificationChannel channel = new NotificationChannel(
            CHANNEL_ID, "RoyaleRL capture", NotificationManager.IMPORTANCE_LOW);
        channel.setDescription("Shown while screen capture sends frames to local inference");
        NotificationManager manager = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (manager != null) manager.createNotificationChannel(channel);
    }
}
