package com.example.ai_chat.simple_model

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

@Composable
fun SimpleModel() {

    val context = LocalContext.current

    // Load saved model or train it for the first time.
    val model = remember(context) {
        loadOrTrainModel(context)
    }

    // Prepare vocabulary mappings.
    val trainingData = remember {
        prepareTrainingData()
    }

    val vocabulary = remember {
        createVocabulary(trainingData) + EOS_TOKEN
    }

    val wordToId = remember {
        createWordToId(vocabulary)
    }

    val idToWord = remember {
        createIdToWord(vocabulary)
    }

    var prompt by rememberSaveable {
        mutableStateOf("")
    }

    var response by remember {
        mutableStateOf("")
    }

    var temperature by remember {
        mutableFloatStateOf(DEFAULT_TEMPERATURE.toFloat())
    }

    var topK by remember {
        mutableIntStateOf(DEFAULT_TOP_K)
    }

    var topP by remember {
        mutableFloatStateOf(DEFAULT_TOP_P.toFloat())
    }

    Column(
        modifier = Modifier.padding(16.dp)
    ) {
        OutlinedTextField(
            value = prompt,
            onValueChange = {
                prompt = it
            },
            label = {
                Text("Enter your prompt")
            },
            modifier = Modifier.fillMaxWidth()
        )

        Spacer(modifier = Modifier.height(12.dp))

        Button(
            onClick = {
                response = generateResponse(
                    prompt = prompt,
                    maxTokens = 10,
                    wordToId = wordToId,
                    model = model,
                    idToWord = idToWord,
                    temperature = temperature.toDouble(),
                    topK = topK,
                    topP = topP.toDouble()
                )

                println("prompt: $prompt, temperature: $temperature, topK: $topK, topP: $topP Response: $response")
            }
        ) {
            Text("Generate Response")
        }

        Spacer(modifier = Modifier.height(16.dp))

        Text(
            text = "Temperature: ${"%.1f".format(temperature)}"
        )

        Slider(
            value = temperature,
            onValueChange = { temperature = it },
            valueRange = 0.1f..2.0f,
            steps = 18
        )

        Text(
            text = if (topK == 0) {
                "Top-K: Disabled"
            } else {
                "Top-K: $topK"
            }
        )

        Slider(
            value = topK.toFloat(),
            onValueChange = {
                topK = it.toInt()
            },
            valueRange = 0f..12f,
            steps = 11
        )

        Text(
            text = "Top-P: ${"%.2f".format(topP)}"
        )

        Slider(
            value = topP,
            onValueChange = {
                topP = it
            },
            valueRange = 0.1f..1.0f,
            steps = 8
        )

        Text(
            text = "Response:",
            fontWeight = FontWeight.Bold
        )

        Text(text = response)
    }
}

@Preview(showBackground = true)
@Composable
fun SimpleModelPreview() {
    Column(
        modifier = Modifier.verticalScroll(rememberScrollState())
    ) {
        SimpleModel()
    }
}