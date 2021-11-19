import pandas as pd
import numpy as np
import datetime
import tensorflow as tf
import sys
import os
import pandas_market_calendars as mcal
import matplotlib.pyplot as plt
from datetime import timedelta
from pandas_datareader import data as dt
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD
from tensorflow.keras import backend as K


class StockModel:
    def __init__(self, stock_code):
        self.stock_code = stock_code
        self.stock_data = self.__getData(stock_code)
        self.mae = 0
        self.ratio = 0
        self.date = ""
        self.x_label = ""
        self.y_label = ""
        self.x_predict = ""
        self.y_predict = ""
        self.model_dir_name = "model"
        self.prediction_dir_name = "predict"

    def __getData(self, stock_code):
        start_date = '1970-01-02'
        end_date = datetime.date.today()
        stock_data = dt.DataReader(stock_code, 'yahoo', start_date, end_date)
        return stock_data

    def dataCleaning(self):
        # Drop null data
        stock_data_copy = self.stock_data.copy()
        stock_data_copy = stock_data_copy.dropna()
        stock_data_copy = stock_data_copy.reset_index()
        if 'index' in stock_data_copy.columns:
            stock_data_copy = stock_data_copy.drop(columns=['index'])

        # Drop unnecessary columns
        stock_data_copy = stock_data_copy.drop(columns=['Adj Close'])
        self.stock_data = stock_data_copy

    def adjustLabels(self):
        y_label = self.stock_data.pop('Close')
        y_label = y_label.drop(range(0, 7))
        y_label = y_label.reset_index()
        y_label = y_label.drop(columns=['index'])

        x_label = self.stock_data.iloc[:-7, :]
        x_label = x_label.reset_index()
        x_label = x_label.drop(columns=['index'])
        x_label = x_label.drop(columns=['Date'])

        self.y_label = y_label
        self.x_label = x_label
        self.x_predict = self.stock_data
        self.date = self.x_predict.pop('Date')

    def dataNormalization(self):
        scale = MinMaxScaler(feature_range=(0, 1))
        new_x_label = scale.fit_transform(self.x_label)
        new_x_predict = scale.fit_transform(self.x_predict)
        new_y_label = scale.fit_transform(self.y_label)

        self.x_label = new_x_label
        self.x_predict = new_x_predict

    def info(self):
        print(f"Tensor Flow Version: {tf.__version__}")
        print(f"Keras Version: {tf.keras.__version__}")
        print()
        print(f"Python {sys.version}")
        print(f"Pandas {pd.__version__}")
        print(tf.config.list_physical_devices())

    def __root_mean_squared_error(self, y_true, y_pred):
        return K.sqrt(K.mean(K.square(y_pred - y_true)))

    def trainModel(self):
        model = Sequential([
            Dense(units=1000, input_shape=(12,), activation='relu',
                  bias_initializer='he_uniform'),
            Dense(units=1000, activation='relu', kernel_initializer='he_uniform',
                  bias_initializer='he_uniform'),
            Dense(units=1, activation='linear')
        ])
        model.compile(optimizer=SGD(learning_rate=0.0001, momentum=0.8), loss=self.__root_mean_squared_error)
        model.fit(x=self.x_label, y=self.y_label, validation_split=0.2, batch_size=10, epochs=100,
                  shuffle=True, verbose=2)

        if not os.path.exists(self.model_dir_name):
            os.mkdir(self.model_dir_name)
            print("Directory ", self.model_dir_name, " Created.")
        model.save(self.model_dir_name + '/ann_model ' + self.stock_code)

    def makePrediction(self):
        model = keras.models.load_model(self.model_dir_name + '/ann_model ' + self.stock_code,
                                        custom_objects={
                                            '__root_mean_squared_error': self.__root_mean_squared_error,
                                            'root_mean_squared_error': self.__root_mean_squared_error
                                        })
        acc = model.predict(x=self.x_label, batch_size=10, verbose=0)
        acc = pd.DataFrame(acc, columns=['Close'])
        self.__calculateAccuracy(self.y_label, acc)

        self.y_predict = model.predict(x=self.x_predict, batch_size=10, verbose=0)
        self.y_predict = pd.DataFrame(self.y_predict, columns=['Close'])

        today = datetime.date.today()
        if not os.path.exists(self.prediction_dir_name):
            os.mkdir(self.prediction_dir_name)
            print("Directory ", self.prediction_dir_name, " Created.")
        self.y_predict.to_csv(self.prediction_dir_name + "/predict" + str(today) + "_" + self.stock_code + ".csv", index=False)

    def visualizePrediction(self):
        today = datetime.date.today()
        self.y_predict = pd.read_csv(self.prediction_dir_name + '/predict' + str(today) + "_" + self.stock_code + '.csv')
        self.__resetDate()
        self.date = self.__getMarket7Day()
        self.y_predict = pd.DataFrame({
            'Date': self.date['Date'],
            'Close': self.y_predict['Close']
        })
        # self.__plot()

    def __plot(self):
        raw_data = self.__getData(self.stock_code)
        raw_data = self.__rawCleaning(raw_data)
        plt.style.use('default')
        plt.figure(figsize=(8, 6))

        plt.title('XYZ Stock Prices Over Time (In IDR)')
        stockData100 = raw_data.tail(200)
        predict100 = self.y_predict.tail(207)

        plt.plot(stockData100['Date'], stockData100['Close'], label='Real', linewidth=0.5)
        plt.plot(predict100['Date'], predict100['Close'], label='Prediction prior 7 days', linewidth=0.5)

        plt.xticks(predict100['Date'][::10], rotation=45)

        if self.ratio != 0:
            topLimit = predict100['Close'] + (predict100['Close'] * self.ratio)
            botLimit = predict100['Close'] - (predict100['Close'] * self.ratio)
            plt.fill_between(predict100['Date'], predict100['Close'], topLimit, alpha=0.25,
                             label='Error Tolerance', color='orange')
            plt.fill_between(predict100['Date'], predict100['Close'], botLimit, alpha=0.25, color='orange')

        plt.legend()
        plt.show()

    def __rawCleaning(self, data):
        # Drop null data
        stock_data_copy = data.copy()
        stock_data_copy = stock_data_copy.dropna()
        stock_data_copy = stock_data_copy.reset_index()
        if 'index' in stock_data_copy.columns:
            stock_data_copy = stock_data_copy.drop(columns=['index'])

        # Drop unnecessary columns
        stock_data_copy = stock_data_copy.drop(columns=['Adj Close'])
        return stock_data_copy

    def __resetDate(self):
        self.date = self.date.drop(range(0, 7))
        self.date = self.date.reset_index()
        self.date = self.date.drop(columns=['index'])

    def __getMarket7Day(self):
        lastDate = self.date['Date'].values[len(self.date) - 1]
        lastMarketDay = datetime.datetime.utcfromtimestamp(lastDate.tolist() / 1e9) + timedelta(days=1)
        month_later = lastMarketDay + timedelta(days=30)
        XIDX = mcal.get_calendar('XIDX')  # Indonesia Market Code
        marketDate = XIDX.schedule(start_date=lastMarketDay, end_date=month_later)

        h7marketDate = marketDate.head(7)  # Takes
        arrayMarketDate = list(h7marketDate.index)
        marketDateDF = pd.DataFrame(arrayMarketDate, columns=['Date'])
        frames = [self.date, marketDateDF]
        predictDate = pd.concat(frames)
        predictDate = predictDate.reset_index()
        predictDate = predictDate.drop(columns=['index'])
        return predictDate

    def __calculateAccuracy(self, real, predict):
        from sklearn.metrics import mean_squared_error
        RMSE = mean_squared_error(real['Close'], predict['Close'], squared=False)

        from sklearn.metrics import r2_score
        R2 = r2_score(real['Close'], predict['Close'])

        from sklearn.metrics import mean_absolute_error
        MAE = mean_absolute_error(real['Close'], predict['Close'])
        self.mae = MAE

        from sklearn.metrics import mean_absolute_percentage_error
        MAPE = mean_absolute_percentage_error(real['Close'], predict['Close'])

        print('RMSE: ' + str(RMSE))
        print('R2: ' + str(R2))
        print('MAE: ' + str(MAE))
        print('MAPE: ' + str(MAPE))

    def trendAccuracy(self, real_data):
        real_data = real_data.reset_index()
        real_data = real_data.drop(columns=['index'])

        predict2 = self.y_predict.iloc[:-7, :]
        predict2 = predict2.reset_index()
        predict2 = predict2.drop(columns=['index'])
        true = 0
        for i in range(len(real_data) - 7):
            now_price = real_data['Close'].values[i]
            predict_price = predict2['Close'].values[i]
            real_price = real_data['Close'].values[i + 7]
            trend_predict = ""
            trend_real = ""
            if now_price > predict_price:
                trend_predict = "down"
            else:
                trend_predict = "up"
            if now_price > real_price:
                trend_real = "down"
            else:
                trend_real = "up"
            if trend_predict == trend_real:
                true += 1
        print("")
        print("total true: " + str(true))
        print("total predict: " + str(len(real_data) - 7))
        percentage = (float(true) / float(len(real_data) - 7)) * 100
        print("percent: " + str(np.round(percentage, 2)) + "%")
        real_data = real_data.drop(range(0, 7))
        price_mean = real_data['Close'].mean()
        print("price mean: " + str(price_mean))
        ratio = self.mae / price_mean
        print("average error to average price ratio: " + str(np.round(ratio, 4)))
        self.ratio = ratio
        self.__plot()

