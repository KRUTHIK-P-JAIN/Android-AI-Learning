package com.example.ai_chat

import android.app.Application
import com.google.firebase.Firebase
import com.google.firebase.initialize
import com.google.firebase.appcheck.appCheck
import com.google.firebase.appcheck.debug.DebugAppCheckProviderFactory

class AiChatApplication : Application() {

    override fun onCreate() {
        super.onCreate()

        // Initialize Firebase first.
        Firebase.initialize(context = this)

        // Use debug App Check provider for local development.
        Firebase.appCheck.installAppCheckProviderFactory(
            DebugAppCheckProviderFactory.getInstance()
        )
    }
}