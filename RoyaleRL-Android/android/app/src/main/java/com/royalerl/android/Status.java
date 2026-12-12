package com.royalerl.android;

import org.json.JSONObject;

/** Immutable snapshot of the Termux backend /status payload. */
final class Status {
    boolean running;
    String rlModel = "unknown";
    String cardModel = "unknown";
    String device = "CPU only";
    String capture = "awaiting native app permission/frame";
    String decisionSummary = "Decision: waiting for first frame";
    String error = "";
    double fps;
    double lastFrameAgeSec;
    Object memoryMb;
    Object freeRamMb;

    static Status from(JSONObject json) {
        Status status = new Status();
        status.running = json.optBoolean("running", false);
        status.rlModel = json.optString("rl_model", "unknown");
        status.cardModel = json.optString("card_model", "unknown");
        String device = json.optString("device", "CPU only");
        status.device = device.isEmpty() ? "CPU only" : device;
        status.capture = json.optString("capture", status.capture);
        String error = json.optString("error", "");
        status.error = "null".equals(error) ? "" : error;
        status.fps = json.optDouble("fps", 0.0);
        JSONObject lastState = json.optJSONObject("last_state");
        if (lastState != null) {
            JSONObject diagnostics = lastState.optJSONObject("decision_diagnostics");
            String decision = lastState.optString("decision_status", "unknown");
            String reason = diagnostics == null ? "" : diagnostics.optString("reason", "");
            String hand = String.valueOf(lastState.optJSONArray("hand"));
            double elixir = lastState.optDouble("elixir", 0.0);
            status.decisionSummary = "Decision: " + decision
                + (reason.isEmpty() ? "" : " · " + reason)
                + " · hand=" + hand + " · elixir=" + elixir;
            if (status.decisionSummary.length() > 260) {
                status.decisionSummary = status.decisionSummary.substring(0, 257) + "…";
            }
        }
        status.memoryMb = json.opt("memory_mb");
        status.freeRamMb = json.opt("free_ram_mb");
        Object last = json.opt("last_frame_at");
        if (last instanceof Number) {
            double epoch = ((Number) last).doubleValue();
            double age = System.currentTimeMillis() / 1000.0 - epoch;
            status.lastFrameAgeSec = Math.max(0.0, Math.round(age * 10.0) / 10.0);
        } else {
            status.lastFrameAgeSec = -1;
        }
        return status;
    }
}
