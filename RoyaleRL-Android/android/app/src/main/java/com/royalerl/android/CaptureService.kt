package com.royalerl.android

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.util.DisplayMetrics
import android.view.WindowManager
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL

class CaptureService : Service() {
    private var projection: MediaProjection? = null
    private var projectionCallback: MediaProjection.Callback? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var worker: HandlerThread? = null
    private var workerHandler: Handler? = null
    private var lastSentAt = 0L
    @Volatile private var stopped = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent == null) { stopSelf(); return START_NOT_STICKY }
        createNotificationChannel()
        val notification = Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("RoyaleRL screen capture")
            .setContentText("Sending frames to local Termux CPU inference")
            .setSmallIcon(android.R.drawable.ic_menu_view)
            .setOngoing(true)
            .build()
        startForeground(NOTIFICATION_ID, notification)
        val resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, 0)
        val token = if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra(EXTRA_RESULT_DATA)
        }
        if (token == null || projection != null) {
            if (token == null) MainActivity.logFromService("MediaProjection token missing")
            return START_NOT_STICKY
        }
        try {
            startCapture(resultCode, token)
        } catch (e: Exception) {
            MainActivity.captureStopped("Capture service failed: ${e.message}")
            stopSelf()
        }
        return START_NOT_STICKY
    }

    private fun startCapture(resultCode: Int, token: Intent) {
        val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projection = manager.getMediaProjection(resultCode, token)
            ?: throw IllegalStateException("MediaProjection permission could not be used")
        val metrics = DisplayMetrics()
        @Suppress("DEPRECATION")
        (getSystemService(Context.WINDOW_SERVICE) as WindowManager).defaultDisplay.getRealMetrics(metrics)
        val width = metrics.widthPixels
        val height = metrics.heightPixels
        val density = metrics.densityDpi
        worker = HandlerThread("RoyaleRL-frame-worker").also { it.start() }
        workerHandler = Handler(worker!!.looper)
        imageReader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2)
        imageReader!!.setOnImageAvailableListener({ reader -> onImage(reader) }, workerHandler)
        projectionCallback = object : MediaProjection.Callback() {
            override fun onStop() {
                MainActivity.captureStopped("MediaProjection stopped by Android/user")
                stopSelf()
            }
        }
        projection!!.registerCallback(projectionCallback!!, workerHandler)
        virtualDisplay = projection!!.createVirtualDisplay(
            "RoyaleRL-Android", width, height, density,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface, null, workerHandler
        ) ?: throw IllegalStateException("Could not create screen virtual display")
        MainActivity.logFromService("MediaProjection active (${width}x${height}); targeting about 1.4 FPS")
    }

    private fun onImage(reader: ImageReader) {
        var image: Image? = null
        var padded: Bitmap? = null
        var frame: Bitmap? = null
        try {
            val acquired = reader.acquireLatestImage() ?: return
            image = acquired
            val now = System.currentTimeMillis()
            if (now - lastSentAt < FRAME_INTERVAL_MS || stopped) return
            lastSentAt = now
            val plane = acquired.planes[0]
            val pixelStride = plane.pixelStride
            val paddedWidth = plane.rowStride / pixelStride
            val paddedBitmap = Bitmap.createBitmap(paddedWidth, acquired.height, Bitmap.Config.ARGB_8888)
            padded = paddedBitmap
            paddedBitmap.copyPixelsFromBuffer(plane.buffer)
            val displayFrame = if (paddedWidth == acquired.width) paddedBitmap else
                Bitmap.createBitmap(paddedBitmap, 0, 0, acquired.width, acquired.height)
            frame = displayFrame
            val output = ByteArrayOutputStream()
            displayFrame.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, output)
            val response = postFrame(output.toByteArray())
            val action = response.optJSONObject("action")
            if (action != null && action.optString("action") == "play_card") {
                performAction(action, acquired.width, acquired.height)
            }
            MainActivity.logFromService("CPU inference ${response.optDouble("fps", 0.0)} FPS; ${if (action == null) "no-op" else "decision received"}")
        } catch (e: Exception) {
            MainActivity.logFromService("Frame/inference error: ${e.message}")
        } finally {
            frame?.let { if (it !== padded && !it.isRecycled) it.recycle() }
            padded?.let { if (!it.isRecycled) it.recycle() }
            image?.close()
        }
    }

    private fun postFrame(bytes: ByteArray): JSONObject {
        val connection = URL("http://127.0.0.1:8765/frame").openConnection() as HttpURLConnection
        try {
            connection.requestMethod = "POST"
            connection.connectTimeout = 5_000
            connection.readTimeout = 90_000
            connection.doOutput = true
            connection.setRequestProperty("Content-Type", "image/jpeg")
            connection.setFixedLengthStreamingMode(bytes.size)
            connection.outputStream.use { it.write(bytes) }
            val code = connection.responseCode
            val stream = if (code in 200..299) connection.inputStream else connection.errorStream
            val body = stream.bufferedReader().use { it.readText() }
            if (code !in 200..299) throw IllegalStateException("backend HTTP $code: $body")
            return JSONObject(body)
        } finally { connection.disconnect() }
    }

    private fun performAction(action: JSONObject, screenWidth: Int, screenHeight: Int) {
        val slot = action.optInt("card_slot", -1)
        val position = action.optJSONArray("position") ?: return
        if (slot !in 0..3 || position.length() < 2) return
        if (!TapAccessibilityService.isReady()) {
            MainActivity.logFromService("Decision not tapped: enable Accessibility service in app")
            return
        }
        val cardBoxes = arrayOf(
            intArrayOf(130, 837, 93, 120), intArrayOf(235, 837, 94, 119),
            intArrayOf(342, 838, 93, 118), intArrayOf(447, 836, 95, 120)
        )
        val box = cardBoxes[slot]
        val cardX = ((box[0] + box[2] / 2.0) * screenWidth / 565.0).toInt()
        val cardY = ((box[1] + box[3] / 2.0) * screenHeight / 1007.0).toInt()
        val targetX = (position.getInt(0) * screenWidth / 565.0).toInt()
        val targetY = (position.getInt(1) * screenHeight / 1007.0).toInt()
        if (cardX !in 0 until screenWidth || cardY !in 0 until screenHeight ||
            targetX !in 0 until screenWidth || targetY !in 0 until screenHeight) {
            MainActivity.logFromService("Tap refused: coordinates out of screen bounds")
            return
        }
        val handler = Handler(mainLooper)
        if (!TapAccessibilityService.tap(cardX, cardY)) {
            MainActivity.logFromService("Card tap dispatch failed")
            return
        }
        handler.postDelayed({
            if (!stopped && !TapAccessibilityService.tap(targetX, targetY)) {
                MainActivity.logFromService("Placement tap dispatch failed")
            }
        }, 180)
    }

    override fun onDestroy() {
        stopped = true
        virtualDisplay?.release()
        virtualDisplay = null
        imageReader?.setOnImageAvailableListener(null, null)
        imageReader?.close()
        imageReader = null
        projection?.let { current ->
            projectionCallback?.let { callback ->
                try { current.unregisterCallback(callback) } catch (_: Exception) { }
            }
            try { current.stop() } catch (_: Exception) { }
        }
        projectionCallback = null
        projection = null
        worker?.quitSafely()
        worker = null
        workerHandler = null
        super.onDestroy()
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            val channel = NotificationChannel(CHANNEL_ID, "RoyaleRL capture", NotificationManager.IMPORTANCE_LOW)
            (getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager).createNotificationChannel(channel)
        }
    }

    companion object {
        const val EXTRA_RESULT_CODE = "projection_result_code"
        const val EXTRA_RESULT_DATA = "projection_result_data"
        private const val CHANNEL_ID = "royalerl_projection"
        private const val NOTIFICATION_ID = 711
        private const val FRAME_INTERVAL_MS = 700L
        private const val JPEG_QUALITY = 72
    }
}
