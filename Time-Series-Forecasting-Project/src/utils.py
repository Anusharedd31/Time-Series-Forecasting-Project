import matplotlib.pyplot as plt

def plot_forecast(df, forecast, model_name="Model Forecast"):
    plt.figure(figsize=(12,6))
    plt.plot(df['Close'], label='Actual Price')
    
    if model_name.lower()=='prophet':
        plt.plot(forecast['ds'], forecast['yhat'], label=model_name)
    else:
        plt.plot(forecast.index, forecast.values, label=model_name)
    
    plt.title(f'{model_name} Forecast')
    plt.xlabel('Date')
    plt.ylabel('Close Price')
    plt.legend()
    plt.show()
