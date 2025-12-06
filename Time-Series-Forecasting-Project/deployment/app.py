import streamlit as st
from src.load_data import load_processed_data
from src.arima_model import train_arima_model, forecast_arima

st.title("Stock Market Forecasting App")

df = load_processed_data('../data/processed/stock_cleaned_data.csv')
st.line_chart(df['Close'])

steps = st.slider("Forecast Steps", 1, 60, 30)
arima_model = train_arima_model(df)
arima_forecast = forecast_arima(arima_model, steps=steps)

st.subheader("ARIMA Forecast")
st.line_chart(arima_forecast)
