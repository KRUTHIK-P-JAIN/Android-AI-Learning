package com.example.ai_chat

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.google.firebase.Firebase
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.GenerativeBackend
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlin.time.TimeSource

class ChatViewModel: ViewModel() {
    private val model = Firebase
        .ai(backend = GenerativeBackend.googleAI())
        .generativeModel(GEMINI_FLASH_LITE)

    val uiState = MutableStateFlow(ChatUIState())
    private var job: Job? = null

    fun onSend() {
        job = viewModelScope.launch {
            updateUIState { it.copy(responseState = ResponseState.Thinking) }

            val prompt = uiState.value.prompt
            val start = TimeSource.Monotonic.markNow()
            var ttft = 0L

            try {
                val tokens = model.countTokens(prompt).totalTokens

                model.generateContentStream(prompt)
                    .collect { chunk ->
                        val text = chunk.text.orEmpty()
                        if (ttft == 0L) {
                            ttft = start.elapsedNow().inWholeMilliseconds
                            startReply(tokens, text, ttft)
                        } else {
                            updateReply { it.copy(response = it.response + text) }
                        }
                    }

                val totalMs = start.elapsedNow().inWholeMilliseconds
                val totalS = "%.1f".format(totalMs / 1000.0)

                updateReply { it.copy(totalResponseTime = totalS) }
            } catch (e: Exception) {
                updateUIState { it.copy(responseState = ResponseState.Error(e.message ?: UNKNOWN_ERROR)) }
            } catch (e: CancellationException) {
                throw e // Stop was tapped: let it cancel
            } finally {
                updateReply { it.copy(isStreaming = false) }
            }
        }
    }

    fun onPromptChange(prompt: String) {
        updateUIState {
            it.copy(prompt = prompt)
        }
    }

    fun onStop() {
        job?.cancel()
    }

    private fun updateReply(
        transform: (ResponseState.Reply) -> ResponseState.Reply
    ) {
        updateUIState { state ->
            val reply = state.responseState as? ResponseState.Reply
                ?: return@updateUIState state

            state.copy(responseState = transform(reply))
        }
    }

    private fun updateUIState(
        transform: (ChatUIState) -> ChatUIState
    ) {
        uiState.update(transform)
    }

    private fun startReply(
        promptTokens: Int,
        firstChunk: String,
        ttft: Long
    ) {
        updateUIState {
            it.copy(
                responseState = ResponseState.Reply(
                    promptTokens = promptTokens,
                    response = firstChunk,
                    timeToFirstTokenMs = ttft,
                    totalResponseTime = "",
                    isStreaming = true
                )
            )
        }
    }
}