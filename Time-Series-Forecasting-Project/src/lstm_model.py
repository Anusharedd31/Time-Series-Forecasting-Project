import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

def create_lstm_dataset(data, time_step=1):
    X, Y = [], []
    for i in range(len(data)-time_step-1):
        X.append(data[i:(i+time_step),0])
        Y.append(data[i + time_step,0])
    return np.array(X), np.array(Y)

def train_lstm(df, time_step=60, epochs=50, batch_size=32):
    close_prices = df['Close'].values.reshape(-1,1)
    scaler = MinMaxScaler(feature_range=(0,1))
    scaled_data = scaler.fit_transform(close_prices)

    X, Y = create_lstm_dataset(scaled_data, time_step)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1],1)))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X, Y, epochs=epochs, batch_size=batch_size, verbose=1)
    return model, scaler

def forecast_lstm(model, last_sequence, future_steps=30, scaler=None):
    temp_seq = last_sequence.copy()
    predictions = []

    for _ in range(future_steps):
        x_input = temp_seq.reshape(1, -1, 1)
        pred = model.predict(x_input, verbose=0)
        predictions.append(pred[0,0])
        temp_seq = np.append(temp_seq[1:], pred[0,0])
    
    if scaler:
        predictions = scaler.inverse_transform(np.array(predictions).reshape(-1,1)).flatten()
    return predictions
