package com.example.ai_chat

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource

@Composable
fun ChatScreen(vm: ChatViewModel) {
    val uiState by vm.uiState.collectAsState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .safeDrawingPadding()
            .padding(dp16)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(dp12)
    ) {
        OutlinedTextField(
            value = uiState.prompt,
            onValueChange = vm::onPromptChange,
            label = {
                Text(stringResource(R.string.ask_gemini))
            },
            modifier = Modifier.fillMaxWidth()
        )

        when(uiState.buttonState) {
            ButtonState.Disabled -> SendButton(enabled = false)
            ButtonState.Send -> SendButton(enabled = true, onClick = vm::onSend)
            ButtonState.Stop -> StopButton(vm::onStop)
        }

        val reply = when (val state = uiState.responseState) {
            ResponseState.Nothing -> EMPTY_STRING

            ResponseState.Thinking -> stringResource(R.string.thinking)

            is ResponseState.Error -> stringResource(R.string.error, state.message)

            is ResponseState.Reply ->
                stringResource(
                    R.string.reply,
                    state.promptTokens,
                    state.response,
                    state.timeToFirstTokenMs,
                    state.totalResponseTime
                )
        }
        Text(reply)
    }
}

@Composable
fun SendButton(
    enabled: Boolean,
    onClick: () -> Unit = {}
) {
    Button(
        onClick = onClick,
        enabled = enabled
    ) {
        Text(stringResource(R.string.send))
    }
}

@Composable
fun StopButton(
    onClick: () -> Unit
) {
    Button(
        onClick = onClick
    ) {
        Text(stringResource(R.string.stop))
    }
}