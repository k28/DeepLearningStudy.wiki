
## ソース
```python
# coding:utf-8

#
# Kerasでゼロから作るDeep LearningのCNNを作成する
#

import keras
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Flatten, Dropout
from keras.layers import Conv2D, MaxPooling2D
from keras import backend as K

import pandas as pd
import matplotlib.pyplot as plt

batch_size = 32
num_classes = 10
epochs = 20

# input image demensions
img_rows, img_cols = 28, 28

# the data, split between tran and sets
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 画像のチャンネルが先か後かでデータをreshapeする
print(K.image_data_format())
if K.image_data_format() == 'channels_first':
    x_train = x_train.reshape(x_train.shape[0], 1, img_rows, img_cols)
    x_test  = x_test.reshape(x_test.shape[0],   1, img_rows, img_cols)
    input_shape = (1, img_rows, img_cols)
else:
    x_train = x_train.reshape(x_train.shape[0], img_rows, img_cols, 1)
    x_test  = x_test.reshape(x_test.shape[0],   img_rows, img_cols, 1)
    input_shape = (img_rows, img_cols, 1)
    #x_train = x_train.reshape(x_train.shape[0], img_cols * img_rows)
    #x_test = x_test.reshape(x_test.shape[0], img_cols * img_rows)
    #input_shape = (img_cols * img_rows,)

#(60000, 28, 28, 1)
print(x_train.shape)

x_train = x_train.astype('float32')
x_test  = x_test.astype('float32')
x_train /= 255
x_test  /= 255
print('x_train shape:', x_train.shape)
print(x_train.shape[0], 'train samples')
print(x_test.shape[0], 'test samples')

# convertclass vectors to binary matrices
# one_hot_label に変換する処理
y_train = keras.utils.to_categorical(y_train, num_classes)
y_test  = keras.utils.to_categorical(y_test, num_classes)

#
# ここからモデルの構築
# Conv-ReLU-Pooling -- Affine-ReLU -- Affine-Softmax
#
model = Sequential()
model.add(Conv2D(30, kernel_size=(5, 5), strides=1,
    activation='relu',
    input_shape=input_shape))
model.add(MaxPooling2D(pool_size=(2, 2)))

# 過学習を防げるか? Dropoutを追加
model.add(Dropout(0.25))

model.add(Flatten())

model.add(Dense(100, activation='relu'))
model.add(Dense(num_classes, activation='softmax'))

#
# 損失関数 交差エントロピー誤差平均
# 最適化関数 Adadelta
#
model.compile(loss=keras.losses.categorical_crossentropy,
        optimizer=keras.optimizers.Adadelta(),
        metrics=['accuracy'])

# 学習を行う
history = model.fit(x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        verbose=1,
        validation_data=(x_test, y_test))

# plot learning history
plt.style.use("ggplot")
df = pd.DataFrame(history.history)
df.index += 1
df.index.name = "epoch"
df[["acc", "val_acc"]].plot(linewidth=2)
plt.savefig("plt_acc_history.pdf")

df[["loss", "val_loss"]].plot(linewidth=2)
plt.savefig("plt_loss_history.pdf")

score = model.evaluate(x_test, y_test)
print("Test loss:", score[0])
print("Test accuracy:", score[1])


```

## 結果
60000/60000 [==============================] - 28s 463us/step - loss: 0.1496 - acc: 0.9542 - val_loss: 0.0542 - val_acc: 0.9803
Epoch 2/20
60000/60000 [==============================] - 27s 450us/step - loss: 0.0565 - acc: 0.9828 - val_loss: 0.0392 - val_acc: 0.9871
Epoch 3/20
60000/60000 [==============================] - 27s 452us/step - loss: 0.0408 - acc: 0.9876 - val_loss: 0.0332 - val_acc: 0.9895
Epoch 4/20
60000/60000 [==============================] - 27s 454us/step - loss: 0.0329 - acc: 0.9900 - val_loss: 0.0373 - val_acc: 0.9882
Epoch 5/20
60000/60000 [==============================] - 27s 452us/step - loss: 0.0279 - acc: 0.9911 - val_loss: 0.0299 - val_acc: 0.9909
Epoch 6/20
60000/60000 [==============================] - 27s 452us/step - loss: 0.0237 - acc: 0.9925 - val_loss: 0.0345 - val_acc: 0.9886
Epoch 7/20
60000/60000 [==============================] - 27s 453us/step - loss: 0.0198 - acc: 0.9938 - val_loss: 0.0346 - val_acc: 0.9897
Epoch 8/20
60000/60000 [==============================] - 27s 452us/step - loss: 0.0174 - acc: 0.9947 - val_loss: 0.0309 - val_acc: 0.9906
Epoch 9/20
60000/60000 [==============================] - 27s 454us/step - loss: 0.0162 - acc: 0.9953 - val_loss: 0.0297 - val_acc: 0.9898
Epoch 10/20
60000/60000 [==============================] - 27s 451us/step - loss: 0.0141 - acc: 0.9956 - val_loss: 0.0332 - val_acc: 0.9899
Epoch 11/20
60000/60000 [==============================] - 27s 452us/step - loss: 0.0122 - acc: 0.9959 - val_loss: 0.0288 - val_acc: 0.9911
Epoch 12/20
60000/60000 [==============================] - 27s 451us/step - loss: 0.0110 - acc: 0.9963 - val_loss: 0.0342 - val_acc: 0.9899
Epoch 13/20
60000/60000 [==============================] - 27s 452us/step - loss: 0.0098 - acc: 0.9967 - val_loss: 0.0315 - val_acc: 0.9905
Epoch 14/20
60000/60000 [==============================] - 27s 452us/step - loss: 0.0081 - acc: 0.9975 - val_loss: 0.0335 - val_acc: 0.9905
Epoch 15/20
60000/60000 [==============================] - 27s 453us/step - loss: 0.0073 - acc: 0.9979 - val_loss: 0.0319 - val_acc: 0.9916
Epoch 16/20
60000/60000 [==============================] - 27s 451us/step - loss: 0.0076 - acc: 0.9976 - val_loss: 0.0326 - val_acc: 0.9915
Epoch 17/20
60000/60000 [==============================] - 27s 454us/step - loss: 0.0070 - acc: 0.9978 - val_loss: 0.0312 - val_acc: 0.9921
Epoch 18/20
60000/60000 [==============================] - 27s 454us/step - loss: 0.0062 - acc: 0.9980 - val_loss: 0.0332 - val_acc: 0.9912
Epoch 19/20
60000/60000 [==============================] - 27s 452us/step - loss: 0.0056 - acc: 0.9983 - val_loss: 0.0332 - val_acc: 0.9913
Epoch 20/20
60000/60000 [==============================] - 27s 452us/step - loss: 0.0053 - acc: 0.9984 - val_loss: 0.0355 - val_acc: 0.9905
10000/10000 [==============================] - 1s 128us/step
Test loss: 0.0354843170603
Test accuracy: 0.9905

![acc history](mnist_study/image/02_plt_acc_history.png)
![loss history](mnist_study/image/02_plt_loss_history.png)


## 考察

前回よりも過学習は防げているが、まだ乖離がある。  
訓練データの損失も前回よりも小さくなっているので、汎化性能も上がっているようだ。


言葉の整理
* lossは損失
* accは精度  
* val_lossはバリデーションデータに対する損失
* val_accはバリデーションデータに対する精度


## 次回のポイント

過学習を防ぐためにDroputを入れて見る

## その他


