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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource

@Composable
fun ChatScreen(vm: ChatViewModel) {
    val uiState by vm.uiState.collectAsState()
    var prompt by remember { mutableStateOf("") }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .safeDrawingPadding()
            .padding(dp16)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(dp12)
    ) {
        OutlinedTextField(
            value = prompt,
            onValueChange = { prompt = it },
            label = {
                Text(stringResource(R.string.ask_gemini))
            },
            modifier = Modifier.fillMaxWidth()
        )

        Button(
            onClick = {
                vm.send(prompt)
            },
            enabled = prompt.isNotBlank()
        ) {
            Text(stringResource(R.string.send))
        }

        val reply = when(uiState) {
            ChatUIState.Thinking -> stringResource(R.string.thinking)
            is ChatUIState.Error -> {
                val message = (uiState as ChatUIState.Error).message
                stringResource(R.string.error, message)
            }
            ChatUIState.Nothing -> EMPTY_STRING
            is ChatUIState.Reply -> {
                (uiState as ChatUIState.Reply).let { value ->
                    stringResource(R.string.tokens, value.promptTokens, value.response)
                }
            }
        }
        Text(reply)
    }
}