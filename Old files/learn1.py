import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Activation, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import shuffle


def root_mean_squared_error(y_true, y_pred):
    return K.sqrt(K.mean(K.square(y_pred - y_true)))


def main():
    data = pd.read_csv('BBCA.JK.csv')
    print(data.isna().sum())
    data = data.dropna()
    print(data.isna().sum())
    date = data.pop('Date')
    date = date.reset_index()
    date = date.drop(columns=['index'])
    print(date)
    data = data.drop(columns=['Adj Close'])
    y = data.pop('Close')  # Seperate label
    data_sample, y_label = shuffle(data, y)  # Remove pattern
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_x = scaler.fit_transform(data_sample)
    non_shuffled_scaled_x = scaler.fit_transform(data)
    model = Sequential([
        Dense(units=400, input_shape=(4,), activation='relu'),
        Dense(units=2500, activation='relu'),
        Dense(units=2500, activation='relu'),
        Dense(units=1, activation='linear')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss=root_mean_squared_error)
    model.fit(x=scaled_x, y=y_label, validation_split=0.2, batch_size=5, epochs=50, shuffle=True, verbose=2)
    predictions = model.predict(x=non_shuffled_scaled_x, batch_size=10, verbose=0)
    # predict = pd.DataFrame(predictions, columns=['Close'])
    # submit = pd.concat([date, predict], axis=1)
    # submit.to_csv('predict1.csv', index=False)





    # print(f"Tensor Flow Version: {tf.__version__}")
    # print(f"Keras Version: {tensorflow.keras.__version__}")
    # print()
    # print(f"Python {sys.version}")
    # print(f"Pandas {pd.__version__}")
    # gpu = tf.config.list_physical_devices()
    # print(gpu)


if __name__ == '__main__':
    main()
