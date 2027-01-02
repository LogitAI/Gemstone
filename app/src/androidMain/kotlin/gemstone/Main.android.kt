package io.github.thisisthepy.gemstone

import android.content.Context
import android.content.pm.ApplicationInfo
import android.os.Bundle
import android.system.Os
import android.util.Log
import python.multiplatform.env.PythonBootstrap
import python.multiplatform.ffi.Python3
import java.io.File
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.Composable
import androidx.compose.ui.tooling.preview.Preview
import gemstone.framework.network.ChatTransports
import gemstone.framework.network.InAppChatTransport
import gemstone.framework.network.PmpPythonBridge
import gemstone.framework.network.PythonInAppEngine
import gemstone.framework.network.engineThreads
import gemstone.framework.network.http.serverSettings
import gemstone.framework.network.settings.AndroidSettings
import gemstone.framework.ui.viewmodel.AIModelViewModel
import gemstone.framework.ui.viewmodel.ChatViewModel
import gemstone.App


class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        AndroidSettings.init(this)  // the settings stores need a context (SPEC S2.7)
        startEngine()

        setContent {
            App()
        }
    }

    private fun repr(text: String) = "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"

    /**
     * The engine in the app (SPEC S3.1). The chat uses it from the first frame on: Python starts off the main
     * thread with the first call, and a prompt sent before it is up waits for it.
     */
    private fun startEngine() {
        val app = applicationContext
        val hfHome = File(filesDir, "huggingface").absolutePath
        if (ChatTransports.inAppFactory == null) {
            // No server configured (S2.7): chat with the models stored on the device. The settings dialog
            // switches through the same selectFor when the address changes.
            ChatTransports.inAppFactory = {
                InAppChatTransport(PythonInAppEngine(PmpPythonBridge, hfHome, start = { startPython(app, hfHome) }))
            }
        }
        ChatTransports.selectFor(serverSettings.addressText)
        if (ChatTransports.active !== ChatTransports.server) AIModelViewModel.refreshAIModels()
        val debuggable = applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0
        if (debuggable && intent.getBooleanExtra("pythonCheck", false)) pythonCheck(hfHome)
    }

    private fun startPython(context: Context, hfHome: String) = synchronized(ChatTransports) {
        Os.setenv("HF_HOME", hfHome, true)  // hf_xet writes logs there
        // Android default (leader, 2026-12-04): hf_xet's TLS (rustls-platform-verifier) must be initialised
        // through JNI with a Context on Android, which Python cannot do: it panics. Downloads take
        // huggingface_hub's plain HTTPS path instead (#42). A value already set wins.
        Os.setenv("HF_HUB_DISABLE_XET", "1", false)
        // torchnative reads its thread count from here, once: before Python starts (SPEC S3.1).
        engineThreads().toString().let { threads ->
            Os.setenv("RAYON_NUM_THREADS", threads, false)
            Os.setenv("CANDLE_NUM_THREADS", threads, false)
        }
        PythonBootstrap.initialize(context)
    }

    /**
     * The device checks of #42, for a debug build started with `--ez pythonCheck true`. Not part of a normal
     * start: they download a model, load it beside the user's and replace the engine's configuration.
     */
    private fun pythonCheck(hfHome: String) {
        val app = applicationContext
        Thread {
            val report = File(filesDir, "python-load-check.txt")
            try {
                startPython(app, hfHome)
                Python3.exec("import gemstone_ondevice\ngemstone_ondevice.load_check(${repr(report.absolutePath)})")
                Log.i("GemstonePython", report.readText())
                val model = File(filesDir, "python-model-check.txt")
                Python3.exec("gemstone_ondevice.model_check(${repr(model.absolutePath)})")
                Log.i("GemstonePython", model.readText())
            } catch (error: Throwable) {
                report.writeText("FAIL bootstrap ${error::class.simpleName}: ${error.message}\n")
                Log.e("GemstonePython", "load check failed", error)
            }
        }.start()
    }

    override fun onStart() {
        super.onStart()
        AIModelViewModel.onForeground()
    }

    override fun onStop() {
        super.onStop()
        AIModelViewModel.onBackground()
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        // TRIM_MEMORY_UI_HIDDEN only says that the app left the screen, which onStop handles.
        @Suppress("DEPRECATION")
        if (level >= TRIM_MEMORY_RUNNING_LOW && level != TRIM_MEMORY_UI_HIDDEN) AIModelViewModel.onLowMemory()
    }

    override fun onDestroy() {
        super.onDestroy()
        ChatViewModel.onCleared()
    }
}

@Preview
@Composable
fun AppAndroidPreview() {
    App()
}
