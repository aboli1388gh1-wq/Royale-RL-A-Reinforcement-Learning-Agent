package com.royalerl.android

import android.app.Activity
import androidx.activity.ComponentActivity
import android.content.Context
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import org.json.JSONObject

class MainActivity : ComponentActivity() {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val executor = Executors.newSingleThreadExecutor()
    private lateinit var modelLabel: TextView
    private lateinit var cpuLabel: TextView
    private lateinit var fpsLabel: TextView
    private lateinit var captureLabel: TextView
    private lateinit var errorLabel: TextView
    private lateinit var logView: TextView
    @Volatile private var captureGranted = false
    @Volatile private var active = false

    private val projectionLauncher = registerForActivityResult(
        androidx.activity.result.contract.ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode != Activity.RESULT_OK || result.data == null) {
            captureGranted = false
            captureLabel.text = "Screen capture: permission denied"
            appendLog("Screen capture permission was denied")
            return@registerForActivityResult
        }
        captureGranted = true
        captureLabel.text = "Screen capture: permission granted"
        startBackendAndCapture(result.resultCode, result.data!!)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
        pollStatus()
    }

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(28, 30, 28, 20)
            setBackgroundColor(0xFFF4F7F5.toInt())
        }
        val title = TextView(this).apply {
            text = "RoyaleRL-Android"
            textSize = 26f
            setTextColor(0xFF12382A.toInt())
        }
        root.addView(title, matchWrap())
        root.addView(TextView(this).apply {
            text = "Local CPU inference · MediaProjection"
            textSize = 14f
            setPadding(0, 5, 0, 20)
        }, matchWrap())

        modelLabel = statusText("Models: waiting for Termux backend")
        cpuLabel = statusText("Inference: CPU only")
        fpsLabel = statusText("FPS: —")
        captureLabel = statusText("Screen capture: permission not granted")
        errorLabel = statusText("Error: none").apply { setTextColor(0xFF9B1C1C.toInt()) }
        root.addView(modelLabel, matchWrap())
        root.addView(cpuLabel, matchWrap())
        root.addView(fpsLabel, matchWrap())
        root.addView(captureLabel, matchWrap())
        root.addView(errorLabel, matchWrap())

        val controls = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        controls.addView(Button(this).apply {
            text = "Start"
            setOnClickListener {
                if (active) return@setOnClickListener
                val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                projectionLauncher.launch(manager.createScreenCaptureIntent())
            }
        }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        controls.addView(Button(this).apply {
            text = "Stop"
            setOnClickListener { stopAgent() }
        }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(controls, matchWrap())
        root.addView(Button(this).apply {
            text = "Enable tap control (Accessibility)"
            setOnClickListener { startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) }
        }, matchWrap())

        root.addView(TextView(this).apply {
            text = "Recent log"
            textSize = 16f
            setPadding(0, 18, 0, 4)
        }, matchWrap())
        logView = TextView(this).apply {
            text = "Waiting for status…"
            textSize = 12f
            setTextColor(0xFF26332D.toInt())
            setPadding(8, 8, 8, 8)
        }
        val scroll = ScrollView(this).apply { addView(logView) }
        root.addView(scroll, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))
        setContentView(root)
    }

    private fun statusText(initial: String) = TextView(this).apply {
        text = initial
        textSize = 14f
        setTextColor(0xFF25332C.toInt())
        setPadding(0, 5, 0, 5)
    }

    private fun matchWrap() = LinearLayout.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
    )

    private fun startBackendAndCapture(resultCode: Int, token: Intent) {
        modelLabel.text = "Models: loading original checkpoints on CPU…"
        appendLog("Requesting strict CPU load: rl_agent.pt + hand_classifier_best.pth")
        executor.execute {
            try {
                val response = request("POST", "/start", timeoutMs = 180_000)
                if (!response.optBoolean("running", false)) {
                    throw IllegalStateException(response.optString("error", "Backend did not enter running state"))
                }
                val intent = Intent(this, CaptureService::class.java)
                    .putExtra(CaptureService.EXTRA_RESULT_CODE, resultCode)
                    .putExtra(CaptureService.EXTRA_RESULT_DATA, token)
                if (Build.VERSION.SDK_INT >= 26) startForegroundService(intent) else startService(intent)
                active = true
                appendLog("Models ready. Starting MediaProjection stream.")
            } catch (e: Exception) {
                captureGranted = false
                mainHandler.post {
                    captureLabel.text = "Screen capture: granted, stream not started"
                    errorLabel.text = "Error: ${e.message ?: e.javaClass.simpleName}"
                }
                appendLog("Start failed: ${e.message}")
            }
        }
    }

    private fun stopAgent() {
        active = false
        stopService(Intent(this, CaptureService::class.java))
        captureGranted = false
        captureLabel.text = "Screen capture: stopped"
        appendLog("Stop requested")
        executor.execute {
            try { request("POST", "/stop", timeoutMs = 5_000) }
            catch (e: Exception) { appendLog("Backend stop: ${e.message}") }
        }
    }

    private fun pollStatus() {
        executor.execute {
            try {
                val obj = request("GET", "/status", timeoutMs = 4_000)
                mainHandler.post {
                    val rl = obj.optString("rl_model", "unknown")
                    val card = obj.optString("card_model", "unknown")
                    modelLabel.text = "Models: RL $rl · Cards $card"
                    cpuLabel.text = "Inference: ${obj.optString("device", "CPU only")} · RSS ${obj.opt("memory_mb")} MB · free ${obj.opt("free_ram_mb")} MB"
                    fpsLabel.text = "FPS: ${obj.optDouble("fps", 0.0)}"
                    if (captureGranted && active) captureLabel.text = "Screen capture: MediaProjection active"
                    val err = obj.optString("error", "")
                    errorLabel.text = if (err.isBlank() || err == "null") "Error: none" else "Error: $err"
                }
            } catch (_: Exception) {
                mainHandler.post {
                    modelLabel.text = "Models: backend offline (start it in Termux)"
                    cpuLabel.text = "Inference: CPU only"
                }
            }
            mainHandler.postDelayed({ pollStatus() }, 1500)
        }
    }

    private fun request(method: String, path: String, timeoutMs: Int): JSONObject {
        val connection = (URL("http://127.0.0.1:8765$path").openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = timeoutMs.coerceAtMost(15_000)
            readTimeout = timeoutMs
            if (method == "POST") doOutput = true
        }
        try {
            val code = connection.responseCode
            val stream = if (code in 200..299) connection.inputStream else connection.errorStream
            val text = stream.bufferedReader().use { it.readText() }
            val obj = JSONObject(text)
            if (code !in 200..299) throw IllegalStateException(obj.optString("error", "HTTP $code"))
            return obj
        } finally { connection.disconnect() }
    }

    private fun appendLog(message: String) {
        mainHandler.post {
            val previous = if (::logView.isInitialized) logView.text.toString() else ""
            val lines = (previous.lines() + "${java.text.SimpleDateFormat("HH:mm:ss", java.util.Locale.US).format(java.util.Date())}  $message").takeLast(80)
            if (::logView.isInitialized) logView.text = lines.joinToString("\n")
        }
    }

    override fun onDestroy() {
        mainHandler.removeCallbacksAndMessages(null)
        executor.shutdownNow()
        super.onDestroy()
    }

    companion object {
        @Volatile private var current: MainActivity? = null
        fun logFromService(message: String) { current?.appendLog(message) }
        fun captureStopped(message: String) {
            val activity = current ?: return
            activity.mainHandler.post {
                activity.active = false
                activity.captureGranted = false
                activity.captureLabel.text = "Screen capture: stopped"
                activity.appendLog(message)
            }
        }
    }

    override fun onStart() { super.onStart(); current = this }
    override fun onStop() { if (current === this) current = null; super.onStop() }
}
