Airline Passengers LSTM Prediction – Model Updates
Model Changes & Improvements

Dataset Integration via KaggleHub
The dataset is now automatically downloaded using kagglehub, eliminating the need for manual CSV handling. File paths are handled dynamically, making the code compatible with multiple environments including Google Colab.

LSTM Architecture
The LSTM layer has been increased from 10 to 50 neurons to improve learning capacity. Since only a single LSTM layer is used, return_sequences is not needed. The output layer remains a single neuron (Dense(1)) for regression, predicting the number of passengers.

Training Enhancements
The number of training epochs has been increased from 50 to 100 to allow better convergence. A validation split of 0.1 has been added to monitor performance during training. The batch size remains 1 for fine-grained weight updates.

Sequence Preparation
A helper function create_sequences() has been introduced to generate input-output sequences, reducing code repetition and maintaining a consistent time step of 10 for sequence modeling.

Evaluation & Visualization
RMSE is calculated on the inverse-scaled predictions to match the original scale. Predictions are plotted alongside actual passenger numbers for visual inspection of model performance. The model summary and plot are generated automatically and compatible with Colab.

Advantages of Changes

Cleaner, modular code

Better learning capacity due to increased neurons and epochs

Easier evaluation with validation monitoring

Fully compatible with cloud-based notebooks