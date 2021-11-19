import os
from technical_indicators import TechnicalIndicators as TechIndicators
from stock_model import StockModel



def main():
    print("ANN Model prediction for Indonesian Market")
    stock_code = input("Input your stock code (on https://finance.yahoo.com/): ")
    try:
        model = StockModel(stock_code)
    except Exception as e:
        print(e)
        print("Stock code invalid")
        return
    print(len(model.stock_data))
    model.dataCleaning()
    ti = TechIndicators()
    model.stock_data = ti.applyAll(model.stock_data)
    real_data = model.stock_data.copy()
    # print(stock_data)
    model.adjustLabels()
    model.dataNormalization()
    if not os.path.exists('model/ann_model ' + stock_code):
        model.trainModel()
    else:
        is_train = input("Model for the stock existed. Retrain model? (yes/no): ")
        if is_train.lower() == "yes":
            model.trainModel()
    model.makePrediction()
    model.visualizePrediction()
    model.trendAccuracy(real_data)


if __name__ == '__main__':
    main()
