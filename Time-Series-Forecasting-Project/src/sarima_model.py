from statsmodels.tsa.statespace.sarimax import SARIMAX

def train_sarima_model(df, order=(1,1,1), seasonal_order=(1,1,1,12)):
    model = SARIMAX(df['Close'], order=order, seasonal_order=seasonal_order)
    model_fit = model.fit(disp=False)
    return model_fit

def forecast_sarima(model_fit, steps=30):
    forecast = model_fit.get_forecast(steps=steps)
    forecast_mean = forecast.predicted_mean
    return forecast_mean
