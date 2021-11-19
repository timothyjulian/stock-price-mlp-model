import pandas as pd
import matplotlib.pyplot as plt
import datetime
import numpy as np
import pandas_market_calendars as mcal
from pandas_datareader import data as dt
from datetime import timedelta
import tensorflow as tf
import sys
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Activation, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras import backend as K
from tensorflow.keras import regularizers
from sklearn.preprocessing import MinMaxScaler

stockCode = ""

def calculate_accuracy(predict, real):
    from sklearn.metrics import mean_squared_error
    RMSE = mean_squared_error(real['Close'], predict['Close'], squared=False)

    from sklearn.metrics import r2_score
    R2 = r2_score(real['Close'], predict['Close'])

    from sklearn.metrics import mean_absolute_error
    MAE = mean_absolute_error(real['Close'], predict['Close'])

    from sklearn.metrics import mean_absolute_percentage_error
    MAPE = mean_absolute_percentage_error(real['Close'], predict['Close'])

    print('RMSE: ' + str(RMSE))
    print('R2: ' + str(R2))
    print('MAE: ' + str(MAE))
    print('MAPE: ' + str(MAPE))


def root_mean_squared_error(y_true, y_pred):
    return K.sqrt(K.mean(K.square(y_pred - y_true)))

def train_and_predict(x_train, y_train, x_predict):
    global stockCode
    model = Sequential([
        Dense(units=1000, input_shape=(12,), activation='relu',
              bias_initializer='he_uniform'),
        Dense(units=1000, activation='relu', kernel_initializer='he_uniform',
              bias_initializer='he_uniform'),
        Dense(units=1, activation='linear')
    ])
    model.compile(optimizer=SGD(learning_rate=0.0001, momentum=0.8), loss=root_mean_squared_error)
    model.fit(x=x_train, y=y_train, validation_split=0.2, batch_size=10, epochs=100, shuffle=True, verbose=2)

    # acc = model.predict(x=x_train, batch_size=10, verbose=0)
    model.save('model/ann_model ' + stockCode)
    # acc = pd.DataFrame(acc, columns=['Close'])
    # calculate_accuracy(acc, y_train)

    predictions = model.predict(x=x_predict, batch_size=10, verbose=0)
    predictions = pd.DataFrame(predictions, columns=['Close'])
    return predictions

def info():
    print(f"Tensor Flow Version: {tf.__version__}")
    print(f"Keras Version: {tf.keras.__version__}")
    print()
    print(f"Python {sys.version}")
    print(f"Pandas {pd.__version__}")
    print(tf.config.list_physical_devices())

def remove_null_from_TI(data):
    data2 = data.copy()
    data2 = data2.dropna()
    data2 = data2.reset_index()
    data2 = data2.drop(columns=['index'])
    return data2


def adjust_x_y_label(data):
    y_label = data.pop('Close')
    y_label = y_label.drop(range(0, 7))
    y_label = y_label.reset_index()
    y_label = y_label.drop(columns=['index'])

    x_size = len(data)
    x_label = data.iloc[:-7, :]
    x_label = x_label.reset_index()
    x_label = x_label.drop(columns=['index'])
    return x_label, y_label, data

def get_technical_indicators(data):
    data2 = apply_sma(data)
    data2 = apply_ema(data2)
    data2 = apply_smma(data2)
    data2 = apply_lwma(data2)
    return data2

def apply_sma(data):
    data2 = data.copy()
    data2['SMA_7'] = data['Close'].rolling(window=7).mean()
    data2['SMA_30'] = data['Close'].rolling(window=30).mean()
    return data2

def apply_ema(data):
    data2 = data.copy()
    modPrice2 = data['Close'].copy()
    modPrice2.iloc[0:6] = data['SMA_7'].iloc[0:6]
    data2['EMA_7'] = modPrice2.ewm(span=7, adjust=False).mean()

    modPrice1 = data['Close'].copy()
    modPrice1.iloc[0:29] = data['SMA_30'].iloc[0:29]
    data2['EMA_30'] = modPrice1.ewm(span=30, adjust=False).mean()
    return data2

def apply_smma(data):
    data2 = data.copy()
    modPrice2 = data['Close'].copy()
    modPrice2.iloc[0:6] = data['SMA_7'].iloc[0:6]
    data2['SMMA_7'] = modPrice2.ewm(alpha=1 / 7, adjust=True).mean()

    modPrice1 = data['Close'].copy()
    modPrice1.iloc[0:29] = data['SMA_30'].iloc[0:29]
    data2['SMMA_30'] = modPrice1.ewm(alpha=1 / 30, adjust=True).mean()
    return data2

def apply_lwma(data):
    data2 = data.copy()
    data = data.drop(columns=['SMMA_7', 'SMMA_30'])
    data = data.drop(columns=['EMA_7', 'EMA_30'])
    data = data.drop(columns=['SMA_7', 'SMA_30'])

    dataCopy = data.copy()
    LWMA_7 = wma(dataCopy, 'Close', 7, True)

    dataCopy = data.copy()
    LWMA_30 = wma(dataCopy, 'Close', 30, True)

    data2['LWMA_7'] = LWMA_7['Close_WMA_7']
    data2['LWMA_30'] = LWMA_30['Close_WMA_30']
    return data2

def wma(df, column='close', n=20, add_col=False):
    weights = np.arange(1, n + 1)
    wmas = df[column].rolling(n).apply(lambda x: np.dot(x, weights) /
                                       weights.sum(), raw=True).to_list()
    if add_col == True:
        df[f'{column}_WMA_{n}'] = wmas
        return df
    else:
        return wmas


def data_cleaning(data):
    # Drop NaN
    data2 = data.dropna()
    data2 = data2.reset_index()
    if 'index' in data2.columns:
        data2 = data2.drop(columns=['index'])

    # Drop unnecessary columns
    data2 = data2.drop(columns=['Adj Close'])
    return data2

def data_normalization(x_label):
    scaler = MinMaxScaler(feature_range=(0, 1))
    new_x = scaler.fit_transform(x_label)
    return new_x

def get_data():
    global stockCode
    start_date = '1970-01-02'
    end_date = datetime.date.today()
    stockData = dt.DataReader(stockCode, 'yahoo', start_date, end_date)
    return stockData

def make_predict(x_train, y_train, x_predict):
    global stockCode
    model = keras.models.load_model('model/ann_model ' + stockCode,
                                    custom_objects={
                                        'root_mean_squared_error': root_mean_squared_error,
                                    })
    acc = model.predict(x=x_train, batch_size=10, verbose=0)
    acc = pd.DataFrame(acc, columns=['Close'])
    calculate_accuracy(acc, y_train)

    predictions = model.predict(x=x_predict, batch_size=10, verbose=0)
    predictions = pd.DataFrame(predictions, columns=['Close'])
    return predictions


def saveCSV(prediction):
    global stockCode
    today = datetime.date.today()
    prediction.to_csv("predict/predict" + str(today) + "_" + stockCode + ".csv", index=False)

def visualizePrediction(date):
    global stockCode
    today = datetime.date.today()
    prediction = pd.read_csv('predict/predict' + str(today) + "_" + stockCode +  '.csv')
    date = date.drop(range(0, 7))
    date = date.reset_index()
    date = date.drop(columns=['index'])
    x = datetime.date.today()
    y = x + timedelta(days=30)
    XIDX = mcal.get_calendar('XIDX')
    marketDate = XIDX.schedule(start_date=x, end_date=y)
    h7marketDate = marketDate.head(7)
    arrayMarketDate = list(h7marketDate.index)
    marketDateDF = pd.DataFrame(arrayMarketDate, columns=['Date'])
    frames = [date, marketDateDF]
    predictDate = pd.concat(frames)
    predictDate = predictDate.reset_index()
    predictDate = predictDate.drop(columns=['index'])
    predict = pd.DataFrame({
        'Date': predictDate['Date'],
        'Close': prediction['Close']
    })
    stockData = get_data()
    stockData = data_cleaning(stockData)
    plt.style.use('default')
    plt.figure(figsize=(18, 8))

    plt.title('XYZ Stock Prices Over Time (In IDR)')
    stockData100 = stockData.tail(100)
    predict100 = predict.tail(107)

    plt.plot(stockData100['Date'], stockData100['Close'], label='Real', linewidth=0.5)
    plt.plot(predict100['Date'], predict100['Close'], label='Prediction prior 7 days', linewidth=0.5)

    plt.xticks(predict100['Date'][::7], rotation=45)

    plt.legend()
    plt.show()


def main():
    global stockCode
    stockCode = input("Input your stock code (on https://finance.yahoo.com/): ")
    stockData = get_data()
    stockData = data_cleaning(stockData)
    stockData = get_technical_indicators(stockData)
    data_technical_indicator = remove_null_from_TI(stockData)
    x_label, y_label, x_predict = adjust_x_y_label(data_technical_indicator)
    x_label = x_label.drop(columns=['Date'])
    date = x_predict.pop('Date')
    x_label = data_normalization(x_label)
    x_predict = data_normalization(x_predict)
    predict = train_and_predict(x_label, y_label, x_predict)
    prediction = make_predict(x_label, y_label, x_predict)
    saveCSV(prediction)
    visualizePrediction(date)


if __name__ == '__main__':
    main()
