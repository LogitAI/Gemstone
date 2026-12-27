package gemstone.framework.ui.compose.screen.chat

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.MoreHoriz
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.animation.core.*
import kotlinx.coroutines.delay
import gemstone.app.generated.resources.*
import gemstone.framework.ui.compose.theme.*
import gemstone.framework.ui.viewmodel.*
import org.jetbrains.compose.resources.stringResource


@Composable
fun ChatScreen(screenWidth: Dp) {
    Column(
        modifier = Modifier.fillMaxSize().imePadding().padding(Dimen.LAYOUT_PADDING)
    ) {
        val uiState by ChatViewModel.uiState.collectAsState()

        Row(
            modifier = Modifier.fillMaxWidth().padding(bottom = Dimen.LIST_ELEMENT_SPACING),
            horizontalArrangement = Arrangement.End,
            verticalAlignment = Alignment.Top
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.Start
            ) {
                TitleText(uiState.titleOrPlaceholder, maxLines = 1)
                CaptionText(AIModelViewModel.selectedAIModelDescription, maxLines = 1)
            }

            Spacer(modifier = Modifier.width(Dimen.LIST_ELEMENT_SPACING))

            Row(
                modifier = Modifier,
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.End
            ) {
                PrimaryFluxIconButton(
                    onClick = {
                        ChatViewModel.reset()
                    },
                    iconResource = IconResource.Vector(Icons.Default.Add),
                    iconDescription = stringResource(Res.string.chat_new_chat_icon_desc),
                    shape = MaterialTheme.shapes.extraLarge
                )
                SecondaryFluxIconButton(
                    onClick = { /* TODO: Handle chat options */ },
                    iconResource = IconResource.Vector(Icons.Default.MoreHoriz),
                    iconDescription = stringResource(Res.string.chat_option_icon_desc),
                    shape = MaterialTheme.shapes.extraLarge
                )
            }
        }

        val listState = rememberLazyListState()
        val messageHistory: List<Conversation> = when (val currentMessage = uiState.currentMessage) {
            null -> uiState.messages
            else -> uiState.messages + listOf(currentMessage)
        }

        uiState.currentMessage?.tools?.let {
            LaunchedEffect(
                messageHistory.size,
                uiState.currentMessage?.assistant,
                uiState.currentMessage?.thoughts,
                it.size
            ) {
                if (messageHistory.isNotEmpty()) {
                    val totalItems = messageHistory.size + if (uiState.currentMessage != null) 1 else 0
                    if (totalItems > 0) {
                        listState.animateScrollToItem(totalItems - 1)
                    }
                }
            }
        }

        LazyColumn(
            modifier = Modifier.fillMaxWidth().weight(1f),
            contentPadding = PaddingValues(vertical = Dimen.LIST_ELEMENT_SPACING * 2),
            verticalArrangement = when (messageHistory.isEmpty()) {
                true -> Arrangement.Center
                false -> Arrangement.spacedBy(Dimen.LIST_ELEMENT_SPACING, Alignment.Top)
            },
            horizontalAlignment = Alignment.CenterHorizontally,
            state = listState
        ) {
            if (messageHistory.isEmpty()) {
                item {
                    Column(
                        modifier = Modifier.widthIn(max = 500.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        TitleText(
                            "Hi there, ${SettingsViewModel.userFirstName}!",
                            fontWeight = FontWeight.ExtraBold,
                            fontSize = 38.sp,
                            textAlign = TextAlign.Center,
                            lineHeight = 38.sp
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        TitleText(
                            "What would you like to know?",
                            fontSize = 30.sp,
                            textAlign = TextAlign.Center,
                            lineHeight = 30.sp
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        CaptionText(
                            "Start collaborate with the chat bot AI through examples with buttons below or write something in your mind.",
                            color = Color.Gray,
                            textAlign = TextAlign.Center
                        )
                    }
                    Spacer(modifier = Modifier.height(32.dp))

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        val presets = mapOf(
                            "학사 일정" to Pair(Res.drawable.book_fill, "수강신청 언제야?"),
                            "공지 사항" to Pair(Res.drawable.pencil_fill, "최신 공지사항 알려줘!"),
                            "식단 안내" to Pair(Res.drawable.fork_knife, "오늘 학식은?"),
                            "셔틀 버스" to Pair(Res.drawable.bus_front_fill, "셔틀 버스 언제와?"),
                        )
                        for (data in presets) {
                            BlurredFluxCard(
                                onClick = {
                                    ChatViewModel.setMessageInput(data.value.second)
                                },
                                modifier = Modifier.padding(Dimen.LAYOUT_PADDING / 2).size(120.dp),
                                iconModifier = Modifier.size(34.dp),
                                iconResource = IconResource.Drawable(data.value.first),
                                iconDescription = data.key,
                                hoverAnimation = HoverAnimation(0f, -20f),
                                shape = MaterialTheme.shapes.large.copy(Dimen.BIG_BUTTON_CORNER_RADIUS),
                                contentPadding = PaddingValues(Dimen.BIG_BUTTON_PADDING),
                                elevation = ButtonDefaults.buttonElevation(1.dp),
                                colors = ButtonColors(
                                    containerColor = MaterialTheme.colorScheme.secondary,
                                    contentColor = MaterialTheme.colorScheme.onSecondary,
                                    disabledContainerColor = MaterialTheme.colorScheme.secondary.copy(alpha = 0.7f),
                                    disabledContentColor = MaterialTheme.colorScheme.onSecondary.copy(alpha = 0.5f)
                                )
                            ) {
                                Spacer(modifier = Modifier.height(14.dp))
                                BodyText(data.key, fontSize = 14.sp)
                                Spacer(modifier = Modifier.height(2.dp))
                                CaptionText(data.value.second, letterSpacing = (-1).sp, fontSize = 12.sp)
                            }
                        }
                    }
                }
            } else {
                for ((index, message) in messageHistory.withIndex()) {
                    item {
                        ConversationBox(
                            userContent = message.user,
                            assistantContent = message.assistant,
                            thoughts = Triple(message.thoughts, message.thoughtElapsed.toInt(), message.isThinking),
                            tools = message.tools.map {
                                Triple(it.key.split("():")[0].trim(), it.value, it.key.split("():")[1].trim())
                            },
                            isStreaming = (index == messageHistory.size-1) && (uiState.currentMessage != null)
                        )
                    }
                }
            }
        }

        // A failed turn (SPEC S2.3, #39): the error, Retry (when there is a prompt to resend) and Dismiss
        uiState.error?.let { error ->
            Row(
                modifier = Modifier.fillMaxWidth().padding(top = Dimen.LAYOUT_PADDING),
                horizontalArrangement = Arrangement.Center
            ) {
                Surface(
                    color = MaterialTheme.colorScheme.errorContainer,
                    shape = MaterialTheme.shapes.large,
                    modifier = if (screenWidth >= 800.dp) Modifier.width(700.dp) else Modifier.weight(1f)
                ) {
                    Row(
                        modifier = Modifier.padding(start = 16.dp, end = 4.dp, top = 4.dp, bottom = 4.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = error,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                            fontFamily = SuiteFontFamily,
                            fontSize = 14.sp,
                            modifier = Modifier.weight(1f)
                        )
                        if (uiState.failedPrompt != null) {
                            TextButton(onClick = { ChatViewModel.retry() }) {
                                Text(stringResource(Res.string.chat_error_retry), fontFamily = SuiteFontFamily)
                            }
                        }
                        TextButton(onClick = { ChatViewModel.clearError() }) {
                            Text(stringResource(Res.string.chat_error_dismiss), fontFamily = SuiteFontFamily)
                        }
                    }
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth().padding(top = Dimen.LAYOUT_PADDING),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically
        ) {
            SecondaryFluxButton(
                onClick = {},
                modifier = if (screenWidth >= 800.dp) Modifier.width(700.dp) else Modifier.weight(1f),
                elevation = ButtonDefaults.buttonElevation(0.4.dp),
                clickAnimation = Dimen.SURFACE_CLICK_ANIMATION,
                hoverAnimation = null,
                interactionSource = remember { NoRippleInteractionSource() },
                enabled = false,
                shape = MaterialTheme.shapes.extraLarge,
                contentPadding = PaddingValues(0.dp)
            ) {
                TertiaryFluxIconButton(
                    onClick = {},
                    iconResource = IconResource.Drawable(Res.drawable.paperclip),
                    iconDescription = "Attach",
                    shape = MaterialTheme.shapes.extraLarge,
                    elevation = ButtonDefaults.buttonElevation(0.dp)
                )
                BasicTextField(
                    value = uiState.messageInput,
                    onValueChange = { ChatViewModel.setMessageInput(it) },
                    modifier = Modifier.weight(1f).padding(vertical = 6.dp),
                    textStyle = TextStyle(
                        color = MaterialTheme.colorScheme.onSecondary,
                        fontFamily = SuiteFontFamily
                    ),
                    decorationBox = { innerTextField ->
                        if (uiState.messageInput.isEmpty()) {
                            Text(
                                text = stringResource(Res.string.chat_message_placeholder)
                                    .replace("me", AIModelViewModel.selectedAIModelOrDefault),
                                style = TextStyle(color = Color.Gray),
                                fontFamily = SuiteFontFamily
                            )
                        }
                        innerTextField()
                    }
                )
            }
            Spacer(modifier = Modifier.width(Dimen.LIST_ELEMENT_SPACING))
            PrimaryFluxIconButton(
                onClick = { ChatViewModel.sendMessage() },
                iconResource = IconResource.Drawable(Res.drawable.arrow_up),
                iconDescription = "Send",
                shape = MaterialTheme.shapes.extraLarge,
                modifier = Modifier.size(44.dp)
            )
        }
    }
}


@Composable
fun ConversationBox(
    userContent: String = "",
    assistantContent: String = "",
    thoughts: Triple<String, Int, Boolean> = Triple("", 0, false),
    tools: List<Triple<String, Boolean, String>> = emptyList(),
    isStreaming: Boolean = false
) {
    MessageBubble(ChatRole.USER, userContent)
    MessageBubble(ChatRole.ASSISTANT, assistantContent, thoughts, tools, isStreaming)
}


@Composable
fun MessageBubble(
    role: ChatRole,
    content: String = "",
    thoughts: Triple<String, Int, Boolean> = Triple("", 0, false),
    tools: List<Triple<String, Boolean, String>> = emptyList(),
    isStreaming: Boolean = false
) {
    if (role == ChatRole.USER) {
        Column(
            modifier = Modifier.fillMaxWidth(),
            horizontalAlignment = Alignment.End,
            verticalArrangement = Arrangement.Top
        ) {
            PrimaryFluxButton(
                onClick = {},
                modifier = Modifier,
                shape = MaterialTheme.shapes.large
            ) {
                BodyText(
                    SettingsViewModel.userInitial,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.ExtraLight,
                    maxLines = 1
                )
            }
            //Spacer(modifier = Modifier.width(Dimen.LIST_ELEMENT_SPACING))
            // A surface, not a button: a press on it starts a text selection (#202)
            FluxSurface(
                color = MaterialTheme.colorScheme.secondary,
                contentColor = MaterialTheme.colorScheme.onSecondary,
                shadowElevation = 0.2.dp,
                shape = MaterialTheme.shapes.extraLarge,
                contentPadding = PaddingValues(vertical = 10.dp, horizontal = 14.dp)
            ) {
                SelectionContainer {  // select and copy (#202)
                    BodyText(content, fontWeight = FontWeight.Light, color = MaterialTheme.colorScheme.primary)
                }
            }
        }
    } else {
        Column(
            modifier = Modifier.fillMaxWidth(),
            horizontalAlignment = Alignment.Start,
            verticalArrangement = Arrangement.Top
        ) {
            var showThoughts by rememberSaveable { mutableStateOf(false) }

            Row(
                modifier = Modifier,
                horizontalArrangement = Arrangement.Start,
                verticalAlignment = Alignment.CenterVertically
            ) {
                PrimaryFluxButton(
                    onClick = {},
                    modifier = Modifier,
                    shape = MaterialTheme.shapes.medium,
                    contentPadding = PaddingValues(vertical = 4.dp, horizontal = 10.dp),
                ) {
                    BodyText(
                        role.value.replaceFirstChar { it.uppercase() },
                        fontSize = 14.sp,
                        fontWeight = FontWeight.ExtraLight,
                        maxLines = 1
                    )
                }
                Spacer(modifier = Modifier.width(Dimen.LIST_ELEMENT_SPACING * 2))
                // SPEC S2.9: string resources, like every other text of the app. #288: the waiting label only while
                // the reply streams; a finished reply that never reasoned has no status line.
                val reasoned = thoughts.third || thoughts.second >= 1 || thoughts.first.isNotBlank()
                val status = when {
                    thoughts.third && thoughts.second < 1 -> stringResource(Res.string.chat_waiting_for_reply)
                    thoughts.third -> stringResource(Res.string.chat_thinking_for, thoughts.second)
                    !reasoned && isStreaming -> stringResource(Res.string.chat_waiting_for_reply)
                    !reasoned -> null
                    else -> stringResource(Res.string.chat_thought_for, thoughts.second)
                }?.plus(if (showThoughts) "  <" else "  >")
                if (status != null) BodyText(
                    status,
                    fontWeight = FontWeight.Light,
                    color = MaterialTheme.colorScheme.primary,
                    letterSpacing = (-0.4).sp,
                    modifier = Modifier.pressClickEffect(
                        onClick = { showThoughts = !showThoughts },
                        animation = Dimen.BUTTON_CLICK_ANIMATION
                    )
                )
            }
            if (showThoughts && thoughts.first.isNotBlank()) {
                val color = MaterialTheme.colorScheme.primary
                val lineOffset = 8.dp
                val horizontalPadding = 8.dp
                //Spacer(modifier = Modifier.height(Dimen.LIST_ELEMENT_SPACING))
                SelectionContainer {
                CaptionText(
                    thoughts.first,
                    color = color,
                    letterSpacing = (-0.2).sp,
                    lineHeight = 16.sp,
                    modifier = Modifier.padding(start = lineOffset + horizontalPadding, end = horizontalPadding)
                        .drawBehind {
                            drawLine(
                                color = color,
                                start = Offset((-lineOffset).toPx(), 0f),
                                end = Offset((-lineOffset).toPx(), size.height),
                                strokeWidth = 1.2.dp.toPx()
                            )
                        }
                )
                }
                Spacer(modifier = Modifier.height(Dimen.LIST_ELEMENT_SPACING))
            }
            for (tool in tools) {
                TertiaryFluxButton(
                    onClick = {},
                    modifier = Modifier.fillMaxWidth().padding(bottom = Dimen.LIST_ELEMENT_SPACING),
                    elevation = ButtonDefaults.buttonElevation(0.4.dp),
                    clickAnimation = ClickAnimation(1f, 0.999f),
                    interactionSource = remember { NoRippleInteractionSource() },
                    hoverAnimation = null,
                    shape = MaterialTheme.shapes.small,
                    contentPadding = PaddingValues(vertical = 6.dp, horizontal = 8.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.Start,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        SubtitleText(
                            (if (tool.second) "✒️" else "⚒️") + "  Function Call:  " + tool.first.split("_")
                                .joinToString(" ") { it.replaceFirstChar { c -> c.uppercase() } },
                            color = MaterialTheme.colorScheme.primary,
                            fontSize = 14.4.sp,
                            maxLines = 1
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Spacer(modifier = Modifier.weight(1f))
                        CaptionText(
                            tool.third.replace("call_", "timestamp: "),
                            fontWeight = FontWeight.Light,
                            color = Color.DarkGray,
                            maxLines = 1
                        )
                    }
                }
            }
            if (content.isNotBlank()) {
                // A surface, not a button: a press on it starts a text selection (#202)
                FluxSurface(
                    color = MaterialTheme.colorScheme.secondary,
                    contentColor = MaterialTheme.colorScheme.onSecondary,
                    shadowElevation = 0.4.dp,
                    border = BorderStroke(1.4.dp, MaterialTheme.colorScheme.tertiary.copy(alpha = 0.5f)),
                    shape = MaterialTheme.shapes.medium,
                    contentPadding = PaddingValues(vertical = 10.dp, horizontal = 14.dp)
                ) {
                    val useRandomRenderer by remember { mutableStateOf(kotlin.random.Random.nextBoolean()) }

                    SelectionContainer {  // select and copy (#202)
                        if (useRandomRenderer) {
                            ChatGPTStyleStreaming(content, isStreaming = isStreaming)
                        } else {
                            StreamingMarkdownText(content, isStreaming = isStreaming)
                        }
                    }
                }
            }
        }
    }
}


@Composable
fun ChatGPTStyleStreaming(
    message: String,
    isStreaming: Boolean = false
) {
    val markdown = remember { GrowingMarkdown() }
    val blocks = remember(message) { markdown.parse(message) }
    MarkdownBlocksView(
        blocks = blocks,
        textColor = MaterialTheme.colorScheme.primary,
        trailingCursor = if (isStreaming) "█" else null
    )
}

fun parseAdvancedMarkdown(builder: AnnotatedString.Builder, text: String) {
    parseInlineMarkdownInto(builder, text)
}

@Composable
fun StreamingMarkdownText(
    text: String,
    isStreaming: Boolean = false
) {
    var cursorVisible by remember { mutableStateOf(true) }

    LaunchedEffect(isStreaming) {
        if (isStreaming) {
            while (true) {
                delay(600)
                cursorVisible = !cursorVisible
            }
        } else {
            cursorVisible = false
        }
    }

    val markdown = remember { GrowingMarkdown() }
    val blocks = remember(text) { markdown.parse(text) }
    val cursor = when {
        !isStreaming -> null
        cursorVisible -> "●"
        else -> " "
    }
    MarkdownBlocksView(
        blocks = blocks,
        textColor = MaterialTheme.colorScheme.primary,
        trailingCursor = cursor
    )
}

fun parseSimpleMarkdownInto(builder: AnnotatedString.Builder, text: String) {
    parseInlineMarkdownInto(builder, text)
}

fun parseAdvancedMarkdownInto(builder: AnnotatedString.Builder, text: String) {
    parseInlineMarkdownInto(builder, text)
}
