package com.example.ai_chat.simple_model

import android.content.Context
import android.util.Log
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import kotlin.math.exp
import kotlin.math.ln


/**
 * Default embedding dimension for our educational model.
 *
 * This value is intentionally small to simplify learning
 * and does not represent a recommended production model size.
 */
private const val DEFAULT_EMBEDDING_DIM = 11

const val EOS_TOKEN = "<EOS>"
private const val DEFAULT_EPOCHS = 1000
private const val DEFAULT_LEARNING_RATE = 0.01
const val DEFAULT_TEMPERATURE = 1.0
const val DEFAULT_TOP_K = 0       // Disabled
const val DEFAULT_TOP_P = 1.0     // Disabled

var idToWord1 = mapOf<Int, String>()

/**
 * Writes a two-dimensional matrix to a binary output stream.
 *
 * Writes the number of rows and columns first, followed
 * by each matrix value in row-major order.
 *
 * @param matrix Matrix to write.
 */
private fun DataOutputStream.writeMatrix(
    matrix: Array<DoubleArray>
) {
    writeInt(matrix.size)
    writeInt(matrix.first().size)

    matrix.forEach { row ->
        row.forEach { value ->
            writeDouble(value)
        }
    }
}

/**
 * Reads a two-dimensional matrix from a binary input stream.
 *
 * Reads the matrix dimensions first, then reconstructs
 * the matrix values in row-major order.
 *
 * @return Reconstructed two-dimensional matrix.
 */
private fun DataInputStream.readMatrix(): Array<DoubleArray> {
    val rows = readInt()
    val columns = readInt()

    return Array(rows) {
        DoubleArray(columns) {
            readDouble()
        }
    }
}

/**
 * Saves trained model parameters to a binary file.
 *
 * Stores embeddings, output weights, and output biases
 * so the model can be reused without training again.
 *
 * @param file Destination file for the saved model.
 * @param model Trained model parameters to persist.
 */
private fun saveModel(
    file: File,
    model: ModelParameters
) {
    DataOutputStream(file.outputStream()).use { output ->
        output.writeMatrix(model.embeddings)
        output.writeMatrix(model.outputWeights)

        output.writeInt(model.outputBias.size)
        model.outputBias.forEach {
            output.writeDouble(it)
        }
    }
}

/**
 * Loads trained model parameters from a binary file.
 *
 * Reconstructs embeddings, output weights, and output biases
 * using the same format as [saveModel].
 *
 * @param file File containing saved model parameters.
 * @return Loaded model parameters.
 */
private fun loadModel(file: File): ModelParameters {
    DataInputStream(file.inputStream()).use { input ->
        val embeddings = input.readMatrix()
        val outputWeights = input.readMatrix()

        val biasSize = input.readInt()
        val outputBias = DoubleArray(biasSize) {
            input.readDouble()
        }

        return ModelParameters(
            embeddings = embeddings,
            outputWeights = outputWeights,
            outputBias = outputBias
        )
    }
}

/**
 * Loads an existing trained model or trains a new one.
 *
 * If a valid saved model exists, it is loaded from internal
 * app storage. Otherwise, the model is initialized, trained,
 * and saved for future use.
 *
 * @param context Android context used to access internal storage.
 * @return Loaded or newly trained model parameters.
 */
fun loadOrTrainModel(
    context: Context
): ModelParameters {

    val file = File(context.filesDir, "simple_model_v1.bin")

    if (file.exists()) {
        try {
            log("Loading saved model...")
            return loadModel(file)
        } catch (_: Exception) {
            log("Saved model is invalid. Training again.")
            // Rebuild if the saved model is corrupted.
            file.delete()
        }
    }

    log("Training new model...")
    // Step 1: Prepare training data
    val trainingData = prepareTrainingData()

    // Step 2: Build vocabulary
    val vocabulary = createVocabulary(trainingData) + EOS_TOKEN

    // Step 3: Create mappings
    val wordToId = createWordToId(vocabulary)

    // Step 4: Create training examples
    val trainingExamples = createTrainingExamples(
        trainingData,
        wordToId
    )

    // Step 5: Initialize embeddings
    val embeddings = initializeEmbeddings(vocabulary.size)

    // Step 7: Initialize output layer
    val outputLayer = initializeOutputLayer(
        embeddingDim = DEFAULT_EMBEDDING_DIM,
        vocabSize = vocabulary.size
    )

    // Step 13: Train model
    trainModel(
        trainingExamples = trainingExamples,
        embeddings = embeddings,
        outputWeights = outputLayer.first,
        outputBias = outputLayer.second,
        epochs = DEFAULT_EPOCHS,
        learningRate = DEFAULT_LEARNING_RATE
    )

    val model = ModelParameters(
        embeddings = embeddings,
        outputWeights = outputLayer.first,
        outputBias = outputLayer.second
    )

    // Save trained weights for future launches.
    saveModel(file, model)
    log("Model training completed and saved.")

    return model
}

/**
 * Provides the text sentences used to train the model.
 *
 * @return List of training sentences.
 */
fun prepareTrainingData(): List<String> =
    listOf(
        "Kotlin is a modern programming language",
        "Kotlin supports object-oriented programming",
        "Kotlin is interoperable with Java"
    )

/**
 * Builds a vocabulary containing all unique tokens in the training data.
 *
 * Tokens are sorted alphabetically to ensure consistent token IDs.
 *
 * @param trainingData List of training sentences.
 * @return List of unique vocabulary tokens.
 */
fun createVocabulary(
    trainingData: List<String>
): List<String> = trainingData
    .flatMap {
        it.split(" ")
    }
    .distinct()
    .sorted()

/**
 * Creates a mapping from each vocabulary token to its numerical ID.
 *
 * @param vocabulary List of vocabulary tokens.
 * @return Map containing token-to-ID mappings.
 */
fun createWordToId(
    vocabulary: List<String>
): Map<String, Int> {
    return vocabulary
        .withIndex()
        .associate { [index, word] -> word to index }
}

/**
 * Creates input-target pairs from the training sentences.
 *
 * Each token is paired with the token immediately following it.
 *
 * @param trainingData List of training sentences.
 * @param wordToId Token-to-ID mapping.
 * @return List of training examples.
 */
private fun createTrainingExamples(
    trainingData: List<String>,
    wordToId: Map<String, Int>
): List<TrainingExample> {
    val examples = mutableListOf<TrainingExample>()

    for (sentence in trainingData) {
        // Append EOS to mark the end of this sentence.
        val tokenIds = tokenize(sentence, wordToId) +
                wordToId.getValue(EOS_TOKEN)

        for (i in 0 until tokenIds.size - 1) {
            examples.add(
                TrainingExample(
                    input = tokenIds[i],
                    target = tokenIds[i + 1]
                )
            )
        }
    }

    return examples
}

/**
 * Initializes the embedding matrix with random weights.
 *
 * Each token in the vocabulary is assigned an embedding vector
 * containing [embeddingDim] numerical values.
 *
 * The embedding matrix has the following dimensions:
 *
 * vocabSize × embeddingDim
 *
 * [embeddingDim] is a model architecture hyperparameter.
 * In real models, it is selected based on model capacity,
 * training data, memory, computational requirements, and experiments.
 *
 * This educational implementation uses [DEFAULT_EMBEDDING_DIM]
 * as the default to keep calculations easy to understand.
 *
 * Initial weights are random starting values that will be
 * adjusted during training through backpropagation.
 *
 * @param vocabSize Total number of tokens in the vocabulary.
 * @param embeddingDim Number of dimensions in each token embedding.
 * @return Embedding matrix containing randomly initialized weights.
 */
private fun initializeEmbeddings(
    vocabSize: Int,
    embeddingDim: Int = DEFAULT_EMBEDDING_DIM
): Array<DoubleArray> = Array(vocabSize) {
    DoubleArray(embeddingDim) {
        Math.random() - 0.5
    }
}

/**
 * Initializes the output layer with random weights and zero biases.
 *
 * The output layer maps an embedding vector to one score
 * for every token in the vocabulary.
 *
 * Weight matrix dimensions:
 * embeddingDim × vocabSize
 *
 * Bias vector dimensions:
 * vocabSize
 *
 * @param embeddingDim Number of values in the input embedding.
 * @param vocabSize Number of possible output tokens.
 * @return Pair containing the output weight matrix and bias vector.
 */
private fun initializeOutputLayer(
    embeddingDim: Int,
    vocabSize: Int
): Pair<Array<DoubleArray>, DoubleArray> {
    val weights = Array(embeddingDim) {
        DoubleArray(vocabSize) {
            Math.random() - 0.5
        }
    }

    val bias = DoubleArray(vocabSize)

    return weights to bias
}

/**
 * Trains the model using the supplied training examples.
 *
 * @param trainingExamples Input-target pairs used for training.
 * @param embeddings Model embedding matrix.
 * @param outputWeights Output layer weight matrix.
 * @param outputBias Output layer bias vector.
 * @param epochs Number of complete passes through the training data.
 * @param learningRate Controls the size of weight updates.
 */
private fun trainModel(
    trainingExamples: List<TrainingExample>,
    embeddings: Array<DoubleArray>,
    outputWeights: Array<DoubleArray>,
    outputBias: DoubleArray,
    epochs: Int = DEFAULT_EPOCHS,
    learningRate: Double = DEFAULT_LEARNING_RATE
) {
    repeat(epochs) {

        var totalLoss = 0.0

        for ((input, target) in trainingExamples) {

            // Step 6: Retrieve input embedding
            val embedding = getEmbedding(
                input,
                embeddings
            )

            // Step 8: Calculate logits
            val logits = calculateLogits(
                embedding,
                outputWeights,
                outputBias
            )

            // Step 9: Calculate probabilities (Softmax)
            val probabilities = softmax(logits)

            // Step 10: Calculate loss
            val loss = calculateLoss(
                probabilities,
                target
            )

            totalLoss += loss

            // Step 11: Calculate gradients (Backpropagation)
            val logitGradients = calculateLogitGradients(
                probabilities,
                target
            )

            val outputWeightGradients =
                calculateOutputWeightGradients(
                    embedding,
                    logitGradients
                )

            val outputBiasGradients =
                calculateOutputBiasGradients(
                    logitGradients
                )

            val embeddingGradients =
                calculateEmbeddingGradients(
                    outputWeights,
                    logitGradients
                )

            // Step 12: Update model weights (Gradient Descent)
            updateModelWeights(
                embeddings = embeddings,
                tokenId = input,
                outputWeights = outputWeights,
                outputBias = outputBias,
                embeddingGradients = embeddingGradients,
                outputWeightGradients = outputWeightGradients,
                outputBiasGradients = outputBiasGradients,
                learningRate = learningRate
            )
        }
    }
}


/**
 * Converts a sentence into numerical token IDs.
 *
 * @param sentence Input sentence.
 * @param wordToId Token-to-ID mapping.
 * @return List of token IDs.
 */
private fun tokenize(sentence: String, wordToId: Map<String, Int>): List<Int> {
    return sentence.split(" ").map { word ->
        wordToId.getValue(word)
    }
}

/**
 * Creates a mapping from each numerical ID back to its vocabulary token.
 *
 * @param vocabulary List of vocabulary tokens.
 * @return Map containing ID-to-token mappings.
 */
fun createIdToWord(
    vocabulary: List<String>
): Map<Int, String> {
    return vocabulary
        .withIndex()
        .associate { [index, word] -> index to word }
}


/**
 * Retrieves the embedding vector for a token.
 *
 * @param tokenId ID of the input token.
 * @param embeddings Embedding matrix.
 * @return Embedding vector for the requested token.
 */
private fun getEmbedding(
    tokenId: Int,
    embeddings: Array<DoubleArray>
): DoubleArray {
    require(tokenId in embeddings.indices) {
        "Invalid token ID: $tokenId"
    }

    return embeddings[tokenId]
}

/**
 * Calculates logits for every vocabulary token using the output layer.
 *
 * Formula:
 * logits = embedding × weights + bias
 *
 * Each output score is calculated by multiplying the embedding
 * values with the corresponding output weights, summing the
 * products, and adding the token's bias.
 *
 * @param embedding Embedding vector of the input token.
 * @param weights Output layer weight matrix.
 * @param bias Output layer bias vector.
 * @return Array of raw scores, one for each vocabulary token.
 */
private fun calculateLogits(
    embedding: DoubleArray,
    weights: Array<DoubleArray>,
    bias: DoubleArray
): DoubleArray {
    val vocabSize = bias.size

    require(weights.size == embedding.size)
    require(weights.all { it.size == vocabSize })

    return DoubleArray(vocabSize) { tokenIndex ->
        var score = bias[tokenIndex]

        for (i in embedding.indices) {
            score += embedding[i] * weights[i][tokenIndex]
        }

        score
    }
}

/**
 * Converts raw logits into probabilities using the softmax function.
 *
 * Formula:
 * P(i) = exp(z_i) / Σ exp(z_j)
 *
 * Where:
 * - z_i is the logit of the current token.
 * - z_j represents the logits of all vocabulary tokens.
 * - P(i) is the probability assigned to token i.
 *
 * Softmax applies the exponential function to each logit
 * and normalizes the results so that all probabilities sum to 1.
 *
 * The maximum logit is subtracted before exponentiation
 * to improve numerical stability.
 *
 * @param logits Raw scores produced by the output layer.
 * @return Probability distribution across all vocabulary tokens.
 */
private fun softmax(
    logits: DoubleArray
): DoubleArray {

    val maxLogit = logits.maxOrNull() ?: return doubleArrayOf()

    val exponentials = logits.map {
        exp(it - maxLogit)
    }

    val sum = exponentials.sum()

    return exponentials.map {
        it / sum
    }.toDoubleArray()
}

/**
 * Calculates cross-entropy loss for one training example.
 *
 * A higher probability assigned to the correct target token
 * results in a lower loss.
 *
 * Formula:
 * loss = -ln(probability of the target token)
 *
 * @param probabilities Probability distribution from softmax.
 * @param targetId ID of the expected next token.
 * @return Cross-entropy loss for this training example.
 */
private fun calculateLoss(
    probabilities: DoubleArray,
    targetId: Int
): Double {
    require(targetId in probabilities.indices) {
        "Invalid target ID: $targetId"
    }

    val targetProbability = probabilities[targetId]
        .coerceAtLeast(1e-15)

    return -ln(targetProbability)
}

/**
 * Calculates gradients of the loss with respect to each logit.
 *
 * Formula:
 * dL/dz[i] = probabilities[i] - expected[i]
 *
 * The expected value is 1 for the target token and 0
 * for every other token.
 *
 * @param probabilities Probability distribution from softmax.
 * @param targetId ID of the expected next token.
 * @return Gradient for each output logit.
 */
private fun calculateLogitGradients(
    probabilities: DoubleArray,
    targetId: Int
): DoubleArray {
    require(targetId in probabilities.indices) {
        "Invalid target ID: $targetId"
    }

    return DoubleArray(probabilities.size) { index ->
        probabilities[index] - if (index == targetId) 1.0 else 0.0
    }
}

/**
 * Calculates gradients of the loss with respect to output weights.
 *
 * Formula:
 * dL/dW[i][j] = embedding[i] * logitGradients[j]
 *
 * @param embedding Input token embedding.
 * @param logitGradients Gradients calculated for each output logit.
 * @return Gradient matrix with dimensions embeddingDim × vocabSize.
 */
private fun calculateOutputWeightGradients(
    embedding: DoubleArray,
    logitGradients: DoubleArray
): Array<DoubleArray> {
    return Array(embedding.size) { i ->
        DoubleArray(logitGradients.size) { j ->
            embedding[i] * logitGradients[j]
        }
    }
}

/**
 * Calculates gradients of the loss with respect to output biases.
 *
 * Formula:
 * dL/db[j] = logitGradients[j]
 *
 * @param logitGradients Gradients calculated for each output logit.
 * @return Gradient for each output bias.
 */
private fun calculateOutputBiasGradients(
    logitGradients: DoubleArray
): DoubleArray {
    return logitGradients.copyOf()
}

/**
 * Calculates gradients of the loss with respect to input embeddings.
 *
 * Formula:
 * dL/de[i] = Σ(W[i][j] * logitGradients[j])
 *
 * @param weights Output layer weight matrix.
 * @param logitGradients Gradients calculated for each output logit.
 * @return Gradient for each embedding dimension.
 */
private fun calculateEmbeddingGradients(
    weights: Array<DoubleArray>,
    logitGradients: DoubleArray
): DoubleArray {
    require(weights.all { it.size == logitGradients.size }) {
        "Output weight dimensions must match logit gradients."
    }

    return DoubleArray(weights.size) { i ->
        var gradient = 0.0

        for (j in logitGradients.indices) {
            gradient += weights[i][j] * logitGradients[j]
        }

        gradient
    }
}

/**
 * Updates model parameters using gradient descent.
 *
 * Formula:
 * parameter = parameter - (learningRate * gradient)
 *
 * Updates:
 * - Embedding vector of the input token.
 * - Output weight matrix.
 * - Output bias vector.
 *
 * @param embeddings Model embedding matrix.
 * @param tokenId ID of the input token being trained.
 * @param outputWeights Output layer weight matrix.
 * @param outputBias Output layer bias vector.
 * @param embeddingGradients Gradients of the input embedding.
 * @param outputWeightGradients Gradients of output weights.
 * @param outputBiasGradients Gradients of output biases.
 * @param learningRate Controls the size of each update.
 */
private fun updateModelWeights(
    embeddings: Array<DoubleArray>,
    tokenId: Int,
    outputWeights: Array<DoubleArray>,
    outputBias: DoubleArray,
    embeddingGradients: DoubleArray,
    outputWeightGradients: Array<DoubleArray>,
    outputBiasGradients: DoubleArray,
    learningRate: Double
) {
    require(tokenId in embeddings.indices)
    require(learningRate > 0.0)
    require(embeddings[tokenId].size == embeddingGradients.size)
    require(outputWeights.size == outputWeightGradients.size)
    require(outputBias.size == outputBiasGradients.size)

    // Update the input token's embedding.
    for (i in embeddingGradients.indices) {
        embeddings[tokenId][i] -=
            learningRate * embeddingGradients[i]
    }

    // Update output weights.
    for (i in outputWeights.indices) {
        for (j in outputWeights[i].indices) {
            outputWeights[i][j] -=
                learningRate * outputWeightGradients[i][j]
        }
    }

    // Update output biases.
    for (j in outputBias.indices) {
        outputBias[j] -=
            learningRate * outputBiasGradients[j]
    }
}

/**
 * Predicts the most likely next token for an input token.
 *
 * @param tokenId ID of the input token.
 * @param embeddings Trained embedding matrix.
 * @param outputWeights Trained output weight matrix.
 * @param outputBias Trained output bias vector.
 * @return ID of the predicted next token.
 */
private fun predictNextToken(
    tokenId: Int,
    embeddings: Array<DoubleArray>,
    outputWeights: Array<DoubleArray>,
    outputBias: DoubleArray,
    temperature: Double,
    topK: Int,
    topP: Double
): Int {
    // Step 6: Retrieve input embedding
    val embedding = getEmbedding(tokenId, embeddings)

    // Step 8: Calculate logits
    val logits = calculateLogits(
        embedding,
        outputWeights,
        outputBias
    )

    // Step 9: Calculate probabilities (Softmax)
    //val probabilities = softmax(logits)
    var probabilities = softmaxWithTemperature(logits, temperature)
    println("Input token: ${idToWord1[tokenId]}")
    println("Temperature: $temperature")
    println("Before filtering: ${probabilities.contentToString()}")

    // Apply Top-K if enabled.
    if (topK > 0) {
        probabilities = applyTopK(probabilities, topK)
        println("K-probabilities: ${probabilities.contentToString()}")
    }

    // Apply Top-P if enabled.
    if (topP < 1.0) {
        probabilities = applyTopP(probabilities, topP)
        println("P-probabilities: ${probabilities.contentToString()}")
    }

    // Select the token with the highest probability
    //return probabilities.indices.maxBy { probabilities[it] }

    return sampleNextToken(probabilities)
}

/**
 * Selects the next token randomly according to its probability.
 *
 * A token with a higher probability has a higher chance
 * of being selected.
 *
 * @param probabilities Probability distribution from softmax.
 * @return ID of the sampled token.
 */
private fun sampleNextToken(
    probabilities: DoubleArray
): Int {
    val randomValue = Math.random()
    var cumulativeProbability = 0.0

    for (i in probabilities.indices) {
        cumulativeProbability += probabilities[i]

        if (randomValue < cumulativeProbability) {
            return i
        }
    }

    // Handles minor floating-point rounding differences.
    return probabilities.lastIndex
}

/**
 * Generates a sequence of tokens starting from an input token.
 *
 * Each predicted token becomes the input for the next prediction.
 *
 * @param startTokenId ID of the initial token.
 * @param maxTokens Maximum number of tokens to generate.
 * @param embeddings Trained embedding matrix.
 * @param outputWeights Trained output weight matrix.
 * @param outputBias Trained output bias vector.
 * @param idToWord Mapping from token IDs to words.
 * @return Generated text sequence.
 */
private fun generateText(
    startTokenId: Int,
    maxTokens: Int,
    embeddings: Array<DoubleArray>,
    outputWeights: Array<DoubleArray>,
    outputBias: DoubleArray,
    idToWord: Map<Int, String>,
    temperature: Double,
    topK: Int,
    topP: Double
): String {
    var currentTokenId = startTokenId

    val generatedTokens = mutableListOf<String>()

    while (generatedTokens.size < maxTokens) {
        // Step 14: Predict the next token
        val predictedTokenId = predictNextToken(
            tokenId = currentTokenId,
            embeddings = embeddings,
            outputWeights = outputWeights,
            outputBias = outputBias,
            temperature = temperature,
            topK = topK,
            topP = topP
        )

        // Stop generation when EOS is predicted.
        if (idToWord.getValue(predictedTokenId) == EOS_TOKEN) {
            break
        }

        val predictedWord = idToWord.getValue(predictedTokenId)
        generatedTokens.add(predictedWord)

        // Step 15: Use predicted token as the next input
        currentTokenId = predictedTokenId
    }

    return generatedTokens.joinToString(" ")
}

/**
 * Generates a text continuation from the supplied prompt.
 *
 * The model uses the last token of the prompt to predict
 * subsequent tokens. Generation stops when EOS is predicted
 * or the maximum token count is reached.
 *
 * @param prompt User-provided text prompt.
 * @param maxTokens Maximum number of tokens to generate.
 * @param wordToId Mapping from words to token IDs.
 * @param idToWord Mapping from token IDs to words.
 * @return Generated continuation of the prompt.
 */
fun generateResponse(
    prompt: String,
    maxTokens: Int,
    wordToId: Map<String, Int>,
    model: ModelParameters,
    idToWord: Map<Int, String>,
    temperature: Double = DEFAULT_TEMPERATURE,
    topK: Int = DEFAULT_TOP_K,
    topP: Double = DEFAULT_TOP_P
): String {

    if (prompt.isBlank()) {
        return "Please enter a prompt."
    }

    val lastWord = prompt.trim()
        .split(Regex("\\s+"))
        .last()

    val lastTokenId = wordToId[lastWord]
        ?: return "Unknown token: $lastWord"

    idToWord1 = idToWord

    return generateText(
        startTokenId = lastTokenId,
        maxTokens = maxTokens,
        embeddings = model.embeddings,
        outputWeights = model.outputWeights,
        outputBias = model.outputBias,
        idToWord = idToWord,
        temperature = temperature,
        topK = topK,
        topP = topP
    ).ifBlank {
        "No continuation generated."
    }
}

/**
 * Converts logits into probabilities using temperature-scaled softmax.
 *
 * Lower temperatures make the probability distribution more
 * concentrated around higher-scoring tokens.
 * Higher temperatures make the distribution more uniform.
 *
 * @param logits Raw scores produced by the output layer.
 * @param temperature Temperature used to scale the logits.
 * @return Temperature-adjusted probability distribution.
 */
fun softmaxWithTemperature(
    logits: DoubleArray,
    temperature: Double
): DoubleArray {
    require(temperature > 0.0) {
        "Temperature must be greater than zero."
    }

    val scaledLogits = DoubleArray(logits.size) { index ->
        logits[index] / temperature
    }

    return softmax(scaledLogits)
}


/**
 * Keeps only the K tokens with the highest probabilities.
 *
 * Removes all other tokens and renormalizes the remaining
 * probabilities so their sum equals 1.
 *
 * @param probabilities Probability distribution from softmax.
 * @param k Maximum number of tokens to retain.
 * @return Filtered and normalized probability distribution.
 */
private fun applyTopK(
    probabilities: DoubleArray,
    k: Int
): DoubleArray {
    require(k > 0) { "K must be greater than 0" }
    require(probabilities.isNotEmpty()) { "Probabilities cannot be empty" }

    val topKIndices = probabilities.indices
        .sortedByDescending { probabilities[it] }
        .take(k)
        .toSet()

    val filteredProbabilities = DoubleArray(probabilities.size) { index ->
        if (index in topKIndices) probabilities[index] else 0.0
    }

    val sum = filteredProbabilities.sum()

    return DoubleArray(probabilities.size) { index ->
        filteredProbabilities[index] / sum
    }
}


/**
 * Keeps the smallest set of highest-probability tokens
 * whose cumulative probability reaches or exceeds P.
 *
 * Removes all other tokens and renormalizes the remaining
 * probabilities so their sum equals 1.
 *
 * @param probabilities Probability distribution from softmax.
 * @param p Cumulative probability threshold, in the range (0, 1].
 * @return Filtered and normalized probability distribution.
 */
private fun applyTopP(
    probabilities: DoubleArray,
    p: Double
): DoubleArray {
    require(p > 0.0 && p <= 1.0) {
        "P must be greater than 0 and at most 1"
    }
    require(probabilities.isNotEmpty()) {
        "Probabilities cannot be empty"
    }

    val sortedIndices = probabilities.indices
        .sortedByDescending { probabilities[it] }

    val retainedIndices = mutableSetOf<Int>()
    var cumulativeProbability = 0.0

    for (index in sortedIndices) {
        retainedIndices.add(index)
        cumulativeProbability += probabilities[index]

        if (cumulativeProbability >= p) break
    }

    val filteredProbabilities = DoubleArray(probabilities.size) { index ->
        if (index in retainedIndices) probabilities[index] else 0.0
    }

    val sum = filteredProbabilities.sum()

    return DoubleArray(probabilities.size) { index ->
        filteredProbabilities[index] / sum
    }
}

private fun log(msg: String) {
    Log.d("Model", msg)
}

/**
 * Represents one input-target pair used for model training.
 *
 * @property input ID of the current token.
 * @property target ID of the expected next token.
 */
data class TrainingExample(
    val input: Int,
    val target: Int
)