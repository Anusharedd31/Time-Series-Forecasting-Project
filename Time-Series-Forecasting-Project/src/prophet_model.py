from prophet import Prophet

def train_prophet_model(df):
    df_prophet = df.reset_index()[['Date','Close']].rename(columns={'Date':'ds','Close':'y'})
    model = Prophet(daily_seasonality=True)
    model.fit(df_prophet)
    return model

def forecast_prophet(model, periods=30):
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return forecast[['ds','yhat','yhat_lower','yhat_upper']]
