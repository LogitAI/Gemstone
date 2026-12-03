package io.github.thisisthepy.gemstone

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
import gemstone.framework.network.settings.AndroidSettings
import gemstone.framework.ui.viewmodel.ChatViewModel
import gemstone.App


class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        AndroidSettings.init(this)  // the settings stores need a context (SPEC S2.7)
        pythonLoadCheck()

        setContent {
            App()
        }
    }

    private fun repr(text: String) = "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"

    /** #42: start the on-device interpreter and import the engine's native dependencies, off the main thread. */
    private fun pythonLoadCheck() {
        Thread {
            val report = File(filesDir, "python-load-check.txt")
            try {
                Os.setenv("HF_HOME", File(filesDir, "huggingface").absolutePath, true)  // hf_xet writes logs there
                // Android default (leader, 2026-12-04): hf_xet's TLS (rustls-platform-verifier) must be initialised
                // through JNI with a Context on Android, which Python cannot do: it panics. Downloads take
                // huggingface_hub's plain HTTPS path instead (#42). A value already set wins.
                Os.setenv("HF_HUB_DISABLE_XET", "1", false)
                PythonBootstrap.initialize(this)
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
