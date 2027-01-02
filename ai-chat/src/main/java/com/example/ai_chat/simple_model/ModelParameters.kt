package com.example.ai_chat.simple_model

/**
 * Holds the trained parameters of the language model.
 *
 * These parameters are learned during training and reused
 * during text generation.
 *
 * @property embeddings Trained token embedding matrix.
 * @property outputWeights Trained output layer weight matrix.
 * @property outputBias Trained output layer bias vector.
 */
class ModelParameters(
    val embeddings: Array<DoubleArray>,
    val outputWeights: Array<DoubleArray>,
    val outputBias: DoubleArray
)
