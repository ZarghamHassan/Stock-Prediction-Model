import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import datetime as dt
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import warnings
warnings.filterwarnings("ignore")

st.title("📈 Stock Price Forecasting Dashboard")

# --- Sidebar for user input ---
ticker = st.sidebar.text_input("Enter Stock Ticker (e.g. TCS.NS)", "TCS.NS")
years = st.sidebar.slider("Years of historical data", 1, 10, 5)
n_splits = st.sidebar.slider("Number of validation splits", 2, 10, 3)
today = dt.date.today()
start_date = today - dt.timedelta(days=years*365)

# --- Load Data ---
@st.cache_data
def load_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end)
    df.reset_index(inplace=True)
    return df

def walk_forward_validation_lstm(series, n_splits, seq_len):
    """
    Performs walk-forward validation for an LSTM model.
    """
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(series.values.reshape(-1,1))

    if len(scaled_data) < n_splits * 2 + seq_len:
        st.warning("Not enough data for walk-forward validation with this many splits.")
        return np.nan, np.nan, np.nan, pd.Series(), pd.Series()

    train_size = int((len(scaled_data) - seq_len) / (n_splits + 1))

    predictions = []
    actuals = []
    test_indices = []

    for i in range(n_splits):
        train_end_index = train_size * (i + 1) + seq_len
        test_start_index = train_end_index
        test_end_index = train_end_index + train_size

        if test_end_index > len(scaled_data):
            test_end_index = len(scaled_data)

        train = scaled_data[:train_end_index]
        test = scaled_data[test_start_index:test_end_index]

        if len(test) == 0:
            continue

        X_train, y_train = [], []
        for j in range(seq_len, len(train)):
            X_train.append(train[j-seq_len:j, 0])
            y_train.append(train[j, 0])
        X_train, y_train = np.array(X_train), np.array(y_train)
        X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

        # Construct test set
        input_data = scaled_data[test_start_index - seq_len : test_end_index]
        X_test, y_test_scaled = [], []
        for j in range(len(input_data) - seq_len):
            X_test.append(input_data[j:j+seq_len, 0])
            y_test_scaled.append(input_data[j+seq_len, 0])

        if not X_test:
            continue

        X_test = np.array(X_test)
        X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
        y_test_unscaled = scaler.inverse_transform(np.array(y_test_scaled).reshape(-1, 1))

        try:
            model = Sequential([
                LSTM(50, return_sequences=True, input_shape=(seq_len, 1)),
                Dropout(0.2),
                LSTM(50),
                Dropout(0.2),
                Dense(1)
            ])
            model.compile(loss="mean_squared_error", optimizer="adam")
            model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)

            pred_scaled = model.predict(X_test)
            pred = scaler.inverse_transform(pred_scaled)

            predictions.extend(pred.flatten())
            actuals.extend(y_test_unscaled.flatten())

            # Correctly align indices for the current test set
            current_test_indices = series.index[test_start_index:test_end_index]
            test_indices.extend(current_test_indices)

        except Exception as e:
            num_predictions_to_add = len(y_test_unscaled)
            predictions.extend([np.nan] * num_predictions_to_add)
            actuals.extend(y_test_unscaled.flatten())
            current_test_indices = series.index[test_start_index:test_end_index]
            test_indices.extend(current_test_indices)

    if not actuals:
        return np.nan, np.nan, np.nan, pd.Series(), pd.Series()

    min_len = min(len(predictions), len(actuals), len(test_indices))
    predictions = predictions[:min_len]
    actuals = actuals[:min_len]
    test_indices = test_indices[:min_len]

    predictions = pd.Series(predictions, index=test_indices)
    actuals = pd.Series(actuals, index=test_indices)

    valid_preds = predictions.dropna()
    valid_actuals = actuals[valid_preds.index]

    if valid_preds.empty:
        return np.nan, np.nan, np.nan, predictions, actuals

    rmse = np.sqrt(mean_squared_error(valid_actuals, valid_preds))
    mae = mean_absolute_error(valid_actuals, valid_preds)
    mape = np.mean(np.abs((valid_actuals - valid_preds) / valid_actuals)) * 100

    return rmse, mae, mape, predictions, actuals

df = load_data(ticker, start_date, today)
if df.empty:
    st.error("No data found for this ticker.")
    st.stop()

st.write("Data Preview:")
st.dataframe(df.head())

# --- Prepare Data ---
df_model = df[["Date", "Close"]].copy()
df_model.set_index("Date", inplace=True)

# --- LSTM ---
try:
    lstm_rmse, lstm_mae, lstm_mape, lstm_pred, lstm_actuals = walk_forward_validation_lstm(df_model[['Close']], n_splits, seq_len=60)
    # Train final model on all data for future forecasting
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df_model.values)
    X, y = [], []
    for i in range(60, len(scaled_data)):
        X.append(scaled_data[i-60:i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    lstm_model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1)
    ])
    lstm_model.compile(loss="mean_squared_error", optimizer="adam")
    lstm_model.fit(X, y, epochs=5, batch_size=32, verbose=0)

except Exception as e:
    lstm_pred, lstm_actuals = pd.Series(), pd.Series()
    lstm_rmse, lstm_mae, lstm_mape = np.nan, np.nan, np.nan
    st.warning(f"LSTM error: {e}")


# --- Metrics ---
st.subheader("📊 Model Performance Metrics")
metrics_df = pd.DataFrame({
    "Model": ["LSTM"],
    "RMSE": [lstm_rmse],
    "MAE": [lstm_mae],
    "MAPE": [lstm_mape]
})
st.dataframe(metrics_df)

# --- Plot ---
st.subheader("📈 Forecast vs Actual Comparison")
fig = go.Figure()
fig.add_trace(go.Scatter(x=lstm_actuals.index, y=lstm_actuals, mode='lines', name='Actual', line=dict(color='black')))
fig.add_trace(go.Scatter(x=lstm_pred.index, y=lstm_pred, mode='lines', name='LSTM'))
fig.update_layout(title="Actual vs Predicted Close Prices (Walk-Forward Validation)", xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig)

# --- Forecast Future ---
st.subheader("Forecast Future Prices")
days = st.slider("Days to forecast", 1, 30, 7)
model_choice = st.selectbox("Choose model", ["LSTM"])

if st.button("Predict Future"):
    future_fig = go.Figure()
    if model_choice == "LSTM":
        try:
            last_seq = scaled_data[-60:]
            input_seq = last_seq.reshape(1, 60, 1)
            future = []
            for _ in range(days):
                pred = lstm_model.predict(input_seq)[0][0]
                future.append(pred)
                input_seq = np.append(input_seq[:, 1:, :], [[[pred]]], axis=1)
            future_unscaled = scaler.inverse_transform(np.array(future).reshape(-1, 1))
            future_dates = pd.date_range(start=df_model.index[-1] + pd.Timedelta(days=1), periods=days)
            future_fig.add_trace(go.Scatter(x=future_dates, y=future_unscaled.flatten(), mode='lines', name='LSTM Forecast'))
            future_fig.update_layout(title="LSTM Future Forecast", xaxis_title="Date", yaxis_title="Price")
            st.plotly_chart(future_fig)
        except Exception as e:
            st.error(f"LSTM prediction error: {e}")