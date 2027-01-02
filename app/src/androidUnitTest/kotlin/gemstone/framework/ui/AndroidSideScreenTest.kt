package gemstone.framework.ui

import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import gemstone.framework.network.ModelInfo
import gemstone.framework.network.settings.AndroidSettings
import gemstone.framework.ui.compose.screen.chat.SideScreen
import gemstone.framework.ui.viewmodel.AIModelViewModel
import org.junit.Rule
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test


/**
 * #286: on Android the app crashed as soon as the side screen drew its model row. A lazy-list item key
 * must fit in a Bundle there, and each model button was keyed by its `ModelInfo`. Desktop never checks
 * this, so the screen is drawn here on Android's framework.
 */
@RunWith(RobolectricTestRunner::class)
class AndroidSideScreenTest {
    @get:Rule
    val compose = createComposeRule()

    private var saved = listOf<ModelInfo>()

    @BeforeTest
    fun models() {
        AndroidSettings.init(RuntimeEnvironment.getApplication())  // what MainActivity does
        saved = AIModelViewModel.availableAIModels
        AIModelViewModel.availableAIModels = listOf(ModelInfo(id = "m/one", name = "One", description = "a model"))
    }

    @AfterTest
    fun restore() {
        AIModelViewModel.availableAIModels = saved
    }

    @Test
    fun theSideScreenDrawsItsModelRowOnAndroid() {
        // The screen has an endless animation, so the clock is stepped by hand: with auto-advance Robolectric
        // never reaches idle and its trace shadow fills the heap
        compose.mainClock.autoAdvance = false
        compose.setContent { SideScreen() }
        compose.mainClock.advanceTimeByFrame()
        compose.onNodeWithText("All").assertExists()
    }
}
