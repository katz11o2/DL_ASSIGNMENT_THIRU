import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from keras.models import Sequential
from keras.layers import Dense, LSTM
from tensorflow.keras.utils import plot_model
import kagglehub

# -----------------------------
# 1. Download and Load Dataset
# -----------------------------
dataset_path = kagglehub.dataset_download("andreazzini/international-airline-passengers")
csv_file = next(f for f in os.listdir(dataset_path) if f.endswith(".csv"))
file_path = os.path.join(dataset_path, csv_file)
print("Using dataset:", file_path)

data = pd.read_csv(file_path)
passengers = data.iloc[:, 1].values.astype('float32').reshape(-1, 1)

# -----------------------------
# 2. Plot Raw Data
# -----------------------------
plt.figure(figsize=(10, 4))
plt.plot(passengers, label='Passengers')
plt.xlabel("Time")
plt.ylabel("Number of Passengers")
plt.title("International Airline Passengers")
plt.grid(True)
plt.legend()
plt.show()

# -----------------------------
# 3. Scale Data
# -----------------------------
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(passengers)

# -----------------------------
# 4. Train-Test Split
# -----------------------------
train_size = int(len(data_scaled) * 0.75)
train_data, test_data = data_scaled[:train_size], data_scaled[train_size:]
print(f"Train size: {len(train_data)}, Test size: {len(test_data)}")

# -----------------------------
# 5. Create Sequences
# -----------------------------
def create_sequences(dataset, time_steps=10):
    X, Y = [], []
    for i in range(len(dataset) - time_steps):
        X.append(dataset[i:i + time_steps, 0])
        Y.append(dataset[i + time_steps, 0])
    X = np.array(X).reshape(-1, 1, time_steps)
    Y = np.array(Y)
    return X, Y

time_steps = 10
trainX, trainY = create_sequences(train_data, time_steps)
testX, testY = create_sequences(test_data, time_steps)

# -----------------------------
# 6. Build LSTM Model
# -----------------------------
model = Sequential([
    LSTM(50, input_shape=(1, time_steps)),
    Dense(1)
])
model.compile(loss='mean_squared_error', optimizer='adam')

# -----------------------------
# 7. Train Model
# -----------------------------
history = model.fit(
    trainX, trainY,
    epochs=100,
    batch_size=1,
    validation_split=0.1,
    verbose=2
)

# -----------------------------
# 8. Model Summary & Visualization
# -----------------------------
model.summary()
plot_model(model, to_file='model_plot.png', show_shapes=True, show_layer_names=True)

# -----------------------------
# 9. Predictions & Inverse Transform
# -----------------------------
train_pred = scaler.inverse_transform(model.predict(trainX))
test_pred = scaler.inverse_transform(model.predict(testX))
trainY_inv = scaler.inverse_transform(trainY.reshape(-1,1))
testY_inv = scaler.inverse_transform(testY.reshape(-1,1))

# -----------------------------
# 10. Calculate RMSE
# -----------------------------
train_rmse = math.sqrt(mean_squared_error(trainY_inv, train_pred))
test_rmse = math.sqrt(mean_squared_error(testY_inv, test_pred))
print(f"Train RMSE: {train_rmse:.2f}")
print(f"Test RMSE: {test_rmse:.2f}")

# -----------------------------
# 11. Plot Predictions
# -----------------------------
train_plot = np.full_like(passengers, np.nan)
train_plot[time_steps:len(train_pred)+time_steps] = train_pred

test_plot = np.full_like(passengers, np.nan)
test_plot[len(train_pred)+time_steps:] = test_pred

plt.figure(figsize=(10, 4))
plt.plot(passengers, label="Actual")
plt.plot(train_plot, label="Train Prediction")
plt.plot(test_plot, label="Test Prediction")
plt.xlabel("Time")
plt.ylabel("Number of Passengers")
plt.title("Airline Passengers Prediction with LSTM")
plt.grid(True)
plt.legend()
plt.show()
