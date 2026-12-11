package com.royalerl.android;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;

/** Minimal loopback HTTP client for the Termux inference server. */
final class Backend {

    private Backend() { }

    static String get(int port, String path, int timeoutMs) throws Exception {
        HttpURLConnection connection = open(port, path);
        connection.setRequestMethod("GET");
        connection.setConnectTimeout(Math.min(timeoutMs, 4_000));
        connection.setReadTimeout(timeoutMs);
        return read(connection);
    }

    static String post(int port, String path, int timeoutMs) throws Exception {
        HttpURLConnection connection = open(port, path);
        connection.setRequestMethod("POST");
        connection.setConnectTimeout(4_000);
        connection.setReadTimeout(timeoutMs);
        connection.setDoOutput(true);
        connection.setFixedLengthStreamingMode(0);
        try (OutputStream out = connection.getOutputStream()) {
            out.write(new byte[0]);
        }
        return read(connection);
    }

    static byte[] postFrame(int port, byte[] jpeg, int timeoutMs,
                            boolean allowTap, String previousActionResult) throws Exception {
        HttpURLConnection connection = open(port, "/frame");
        connection.setRequestMethod("POST");
        connection.setConnectTimeout(4_000);
        connection.setReadTimeout(timeoutMs);
        connection.setDoOutput(true);
        connection.setRequestProperty("Content-Type", "image/jpeg");
        connection.setRequestProperty("X-RoyaleRL-Allow-Tap", allowTap ? "1" : "0");
        connection.setRequestProperty("X-RoyaleRL-Action-Result",
            previousActionResult == null ? "none" : previousActionResult);
        connection.setFixedLengthStreamingMode(jpeg.length);
        try (OutputStream out = connection.getOutputStream()) {
            out.write(jpeg);
        }
        return readBytes(connection);
    }

    private static HttpURLConnection open(int port, String path) throws Exception {
        URL url = new URL("http://127.0.0.1:" + port + path);
        HttpURLConnection connection = (HttpURLConnection) url.openConnection();
        connection.setUseCaches(false);
        // Loopback only: never proxy through a system HTTP proxy.
        connection.setRequestProperty("Connection", "close");
        connection.setRequestProperty("Accept", "application/json");
        return connection;
    }

    private static String read(HttpURLConnection connection) throws Exception {
        return new String(readBytes(connection), "UTF-8");
    }

    private static byte[] readBytes(HttpURLConnection connection) throws Exception {
        try {
            int code = connection.getResponseCode();
            InputStream stream = code >= 200 && code < 300 ? connection.getInputStream() : connection.getErrorStream();
            byte[] body = stream == null ? new byte[0] : drain(stream);
            if (code < 200 || code >= 300) {
                String text = new String(body, "UTF-8");
                String message = text;
                try {
                    JSONObject json = new JSONObject(text);
                    message = json.optString("error", text);
                    JSONObject status = json.optJSONObject("status");
                    if (status != null) {
                        message = message + " | rl=" + status.optString("rl_model", "?")
                            + " card=" + status.optString("card_model", "?");
                    }
                } catch (Exception ignored) { }
                throw new IllegalStateException("HTTP " + code + ": " + message);
            }
            return body;
        } finally {
            connection.disconnect();
        }
    }

    private static byte[] drain(InputStream stream) throws Exception {
        try (InputStream in = stream; ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[8192];
            int read;
            while ((read = in.read(buffer)) > 0) out.write(buffer, 0, read);
            return out.toByteArray();
        }
    }
}
