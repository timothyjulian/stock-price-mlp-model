import pandas as pd
import tensorflow as tf
import numpy as np
import sys
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Activation, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras import backend as K
from tensorflow.keras import regularizers
from sklearn.preprocessing import MinMaxScaler


def info():
    print(f"Tensor Flow Version: {tf.__version__}")
    print(f"Keras Version: {tf.keras.__version__}")
    print()
    print(f"Python {sys.version}")
    print(f"Pandas {pd.__version__}")
    gpu = tf.config.list_physical_devices()
    print(gpu)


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
    data2 = data2.drop(columns=['index'])

    # Drop unnecessary columns
    data2 = data2.drop(columns=['Date','Adj Close'])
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


def get_technical_indicators(data):
    data2 = apply_sma(data)
    data2 = apply_ema(data2)
    data2 = apply_smma(data2)
    data2 = apply_lwma(data2)
    return data2


def data_normalization(data):
    newTI = data.copy()
    newTI = newTI.dropna()
    newTI = newTI.reset_index()
    newTI = newTI.drop(columns=['index'])

    newY_label = newTI.pop('Close')
    newY_label = newY_label.drop(range(0, 7))
    newY_label = newY_label.reset_index()
    newY_label = newY_label.drop(columns=['index'])

    newData = pd.read_csv('BBCA.JK NEW.csv')
    newData2 = newData['Close']
    newData2 = newData2.reset_index()
    newData2 = newData2.drop(columns=['index'])

    frames = [newY_label, newData2]
    newY_label2 = pd.concat(frames)
    newY_label2 = newY_label2.reset_index()
    newY_label2 = newY_label2.drop(columns=['index'])

    scaler = MinMaxScaler(feature_range=(0, 1))
    new_x = scaler.fit_transform(newTI)
    return new_x, newY_label2


def root_mean_squared_error(y_true, y_pred):
    return K.sqrt(K.mean(K.square(y_pred - y_true)))


def train_and_predict(x,y):
    model = Sequential([
        Dense(units=10, input_shape=(12,), activation='relu',
              bias_initializer='he_uniform'),
        Dense(units=10, activation='relu', kernel_initializer='he_uniform',
              bias_initializer='he_uniform'),
        Dense(units=1, activation='linear')
    ])
    model.compile(optimizer=SGD(learning_rate=0.01, momentum=0.8), loss=root_mean_squared_error)
    model.fit(x=x, y=y, validation_split=0.2, batch_size=10, epochs=100, shuffle=True, verbose=2)
    predictions = model.predict(x=x, batch_size=10, verbose=0)
    predict = pd.DataFrame(predictions, columns=['Close'])
    # predict.to_csv('predict10.csv', index=False)
    return predict


def calculate_accuracy(predict):
    from sklearn.metrics import mean_squared_error
    real = pd.read_csv('real.csv')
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


def makeCSV(predict):
    date = pd.read_csv('predict2.csv')
    submission = pd.DataFrame({
        'Date': date['Date'],
        'Close': predict['Close']
    })
    print(submission)
    submission.to_csv("predictNEW.csv", index=False)


def main():
    info()
    # data = pd.read_csv('BBCA.JK.csv')
    # data = data_cleaning(data)
    # data = get_technical_indicators(data)
    # # print(data)
    # # data.to_csv('BBCA_Indicators.csv', index=False)
    # x_train, y_train = data_normalization(data)
    # y_train.to_csv('real.csv', index=False)
    # predict = train_and_predict(x_train, y_train)
    # calculate_accuracy(predict)
    # print(x_train)
    # print(y_train)
    # makeCSV(predict)


if __name__ == '__main__':
    main()
