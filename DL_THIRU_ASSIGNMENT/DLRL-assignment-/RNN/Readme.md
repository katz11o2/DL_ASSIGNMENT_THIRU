Character-Level RNN Text Generator
Overview

This project demonstrates a character-level Recurrent Neural Network (RNN) for text generation.
The model learns patterns from a small input text and predicts the next character iteratively to produce coherent sequences.

This version of the code is optimized for readability, modularity, and better text generation.

Key Features

Character-level RNN for sequence prediction.

Temperature-controlled sampling for creative output.

Customizable seed text and generation length.

Efficient handling of small datasets.

Modular, reusable functions for clarity and maintenance.

Improvements Over Original Version

Enhanced RNN Architecture

RNN units increased from 50 → 128 to capture complex patterns.

Uses standard tanh activation for stable learning.

Efficient One-Hot Encoding

Uses keras.utils.to_categorical for simplicity and efficiency.

Temperature-Based Sampling

Allows control over randomness for diverse and natural text.

Produces less repetitive output.

Flexible Text Generation

generate_text() accepts seed text, output length, and temperature.

Sliding window ensures proper input preparation for sequences.

Training Improvements

Epochs: 100 → 200 for better convergence.

Batch size: reduced to 8 for small datasets.

Seed Handling

Supports seeds shorter than the sequence length automatically.

Code Structure

Modular design separates training, sampling, and generation.

Improved readability, maintainability, and reproducibility.

Dependencies

Python 3.8+

TensorFlow 2.x

Keras

NumPy

Matplotlib (optional for visualization)

Install dependencies:

pip install tensorflow keras numpy matplotlib



This version highlights modular improvements, training enhancements, and output flexibility while keeping a professional and readable layout.