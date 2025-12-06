from statsmodels.tsa.arima.model import ARIMA

def train_arima_model(df, order=(5,1,0)):
    model = ARIMA(df['Close'], order=order)
    model_fit = model.fit()
    return model_fit

def forecast_arima(model_fit, steps=30):
    forecast = model_fit.forecast(steps=steps)
    return forecast
