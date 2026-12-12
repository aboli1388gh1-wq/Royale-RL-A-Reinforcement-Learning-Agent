package com.royalerl.android;

import android.accessibilityservice.AccessibilityService;
import android.accessibilityservice.GestureDescription;
import android.content.ComponentName;
import android.content.Context;
import android.graphics.Path;
import android.provider.Settings;
import android.text.TextUtils;
import android.util.Log;
import android.view.accessibility.AccessibilityEvent;

/**
 * Opt-in Accessibility service used only to dispatch the two taps of one card
 * play (select the card, then place it). It never reads screen content and is
 * inactive until the user enables it in Android settings.
 */
public class TapAccessibilityService extends AccessibilityService {

    private static final String TAG = "RoyaleRL-Tap";
    private static final long TAP_DURATION_MS = 60L;

    private static volatile TapAccessibilityService activeService;

    @Override
    protected void onServiceConnected() {
        super.onServiceConnected();
        activeService = this;
        log("Accessibility tap service connected");
    }

    @Override public void onAccessibilityEvent(AccessibilityEvent event) { }
    @Override public void onInterrupt() { }

    @Override
    public boolean onUnbind(android.content.Intent intent) {
        if (activeService == this) activeService = null;
        log("Accessibility tap service unbound");
        return super.onUnbind(intent);
    }

    @Override
    public void onDestroy() {
        if (activeService == this) activeService = null;
        super.onDestroy();
    }

    private void log(String message) {
        Log.i(TAG, message);
        MainActivity activity = MainActivity.instance();
        if (activity != null) activity.appendLog(message);
    }

    static boolean isReady() {
        return activeService != null;
    }

    static String describeState(Context context) {
        if (isReady()) return "Accessibility connected";
        return isEnabledInSettings(context)
            ? "enabled in Settings; service disconnected"
            : "Accessibility off in Settings";
    }

    /** True when Android's enabled-service list contains this exact component. */
    static boolean isEnabledInSettings(Context context) {
        ComponentName expected = new ComponentName(context, TapAccessibilityService.class);
        String enabled = Settings.Secure.getString(
            context.getContentResolver(), Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES);
        if (enabled == null) return false;
        TextUtils.SimpleStringSplitter splitter = new TextUtils.SimpleStringSplitter(':');
        splitter.setString(enabled);
        while (splitter.hasNext()) {
            ComponentName actual = ComponentName.unflattenFromString(splitter.next());
            if (expected.equals(actual)) return true;
        }
        return false;
    }

    static boolean tap(int x, int y) {
        return tap(x, y, null);
    }

    static boolean tap(int x, int y, AccessibilityService.GestureResultCallback callback) {
        TapAccessibilityService service = activeService;
        if (service == null) return false;
        Path path = new Path();
        path.moveTo((float) x, (float) y);
        GestureDescription gesture = new GestureDescription.Builder()
            .addStroke(new GestureDescription.StrokeDescription(path, 0, TAP_DURATION_MS))
            .build();
        try {
            return service.dispatchGesture(gesture, callback, null);
        } catch (Exception e) {
            Log.e(TAG, "dispatchGesture failed: " + e);
            return false;
        }
    }
}
