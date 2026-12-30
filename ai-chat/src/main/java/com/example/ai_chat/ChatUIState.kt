package com.example.ai_chat

sealed class ChatUIState {
    data object Nothing: ChatUIState()
    data object Thinking: ChatUIState()
    data class Reply(val promptTokens: Int, val response: String): ChatUIState()
    data class Error(val message: String): ChatUIState()
}
