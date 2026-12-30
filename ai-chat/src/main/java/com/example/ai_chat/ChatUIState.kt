package com.example.ai_chat

data class ChatUIState(
    val prompt: String = EMPTY_STRING,
    val responseState: ResponseState = ResponseState.Nothing,
) {
    val buttonState: ButtonState
        get() = when {
            prompt.isBlank() -> ButtonState.Disabled
            responseState.isProcessing -> ButtonState.Stop
            else -> ButtonState.Send
        }
}

sealed interface ResponseState {
    data object Nothing: ResponseState
    data object Thinking: ResponseState
    data class Reply(
        val promptTokens: Int,
        val response: String,
        val timeToFirstTokenMs: Long,
        val totalResponseTime: String,
        val isStreaming: Boolean
    ): ResponseState
    data class Error(val message: String): ResponseState

    val isProcessing: Boolean
        get() = this is Thinking ||
                (this is Reply && isStreaming)
}

sealed interface ButtonState{
    data object Disabled: ButtonState
    data object Send: ButtonState
    data object Stop: ButtonState
}
