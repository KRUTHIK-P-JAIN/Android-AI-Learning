package com.example.ai_chat

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.google.firebase.Firebase
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.GenerativeBackend
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch

class ChatViewModel: ViewModel() {
    private val model = Firebase
        .ai(backend = GenerativeBackend.googleAI())
        .generativeModel(GEMINI_FLASH_LITE)

    val uiState = MutableStateFlow<ChatUIState>(ChatUIState.Nothing)

    fun send(prompt: String) {
        viewModelScope.launch {
            uiState.value = ChatUIState.Thinking

            uiState.value = try {
                val tokens = model.countTokens(prompt).totalTokens
                val reply = model.generateContent(prompt).text

                ChatUIState.Reply(promptTokens = tokens, response = reply.orEmpty())
            } catch (e: Exception) {
                ChatUIState.Error(e.message ?: UNKNOWN_ERROR)
            }
        }
    }
}