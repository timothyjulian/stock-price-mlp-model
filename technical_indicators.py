
import numpy as np


class TechnicalIndicators:
    def applyAll(self, stock_data):
        stock_data_copy = stock_data.copy()
        stock_data_copy = self.applySMA(stock_data_copy)
        stock_data_copy = self.applyEMA(stock_data_copy)
        stock_data_copy = self.applySMMA(stock_data_copy)
        stock_data_copy = self.applyLWMA(stock_data_copy)
        stock_data_copy = self.removeNullTI(stock_data_copy)
        return stock_data_copy

    def applySMA(self, data):
        data2 = data.copy()
        data2['SMA_7'] = data['Close'].rolling(window=7).mean()
        data2['SMA_30'] = data['Close'].rolling(window=30).mean()
        return data2

    def applyEMA(self, data):
        data2 = data.copy()
        modPrice2 = data['Close'].copy()
        modPrice2.iloc[0:6] = data['SMA_7'].iloc[0:6]
        data2['EMA_7'] = modPrice2.ewm(span=7, adjust=False).mean()

        modPrice1 = data['Close'].copy()
        modPrice1.iloc[0:29] = data['SMA_30'].iloc[0:29]
        data2['EMA_30'] = modPrice1.ewm(span=30, adjust=False).mean()
        return data2

    def applySMMA(self, data):
        data2 = data.copy()
        modPrice2 = data['Close'].copy()
        modPrice2.iloc[0:6] = data['SMA_7'].iloc[0:6]
        data2['SMMA_7'] = modPrice2.ewm(alpha=1 / 7, adjust=True).mean()

        modPrice1 = data['Close'].copy()
        modPrice1.iloc[0:29] = data['SMA_30'].iloc[0:29]
        data2['SMMA_30'] = modPrice1.ewm(alpha=1 / 30, adjust=True).mean()
        return data2

    def applyLWMA(self, data):
        data2 = data.copy()
        data = data.drop(columns=['SMMA_7', 'SMMA_30'])
        data = data.drop(columns=['EMA_7', 'EMA_30'])
        data = data.drop(columns=['SMA_7', 'SMA_30'])

        dataCopy = data.copy()
        LWMA_7 = self.__WMA(dataCopy, 'Close', 7, True)

        dataCopy = data.copy()
        LWMA_30 = self.__WMA(dataCopy, 'Close', 30, True)

        data2['LWMA_7'] = LWMA_7['Close_WMA_7']
        data2['LWMA_30'] = LWMA_30['Close_WMA_30']
        return data2

    def removeNullTI(self, data):
        data2 = data.copy()
        data2 = data2.dropna()
        data2 = data2.reset_index()
        data2 = data2.drop(columns=['index'])
        return data2

    def __WMA(self, df, column='close', n=20, add_col=False):
        weights = np.arange(1, n + 1)
        wmas = df[column].rolling(n).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True).to_list()
        if add_col == True:
            df[f'{column}_WMA_{n}'] = wmas
            return df
        else:
            return wmas