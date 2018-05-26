# ねらい
とりあえずKerasで組んでみて動作を確認する

## ソース
```python
# coding:utf-8

#
# Kerasでゼロから作るDeep LearningのCNNを作成する
#

import keras
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Flatten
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
60000/60000 [==============================] - 25s 423us/step - loss: 0.1426 - acc: 0.9567 - val_loss: 0.0482 - val_acc: 0.9844
Epoch 2/20
60000/60000 [==============================] - 25s 411us/step - loss: 0.0486 - acc: 0.9857 - val_loss: 0.0430 - val_acc: 0.9855
Epoch 3/20
60000/60000 [==============================] - 25s 417us/step - loss: 0.0343 - acc: 0.9893 - val_loss: 0.0372 - val_acc: 0.9872
Epoch 4/20
60000/60000 [==============================] - 25s 424us/step - loss: 0.0255 - acc: 0.9926 - val_loss: 0.0339 - val_acc: 0.9892
Epoch 5/20
60000/60000 [==============================] - 26s 425us/step - loss: 0.0194 - acc: 0.9940 - val_loss: 0.0323 - val_acc: 0.9896
Epoch 6/20
60000/60000 [==============================] - 26s 428us/step - loss: 0.0147 - acc: 0.9952 - val_loss: 0.0341 - val_acc: 0.9894
Epoch 7/20
60000/60000 [==============================] - 27s 446us/step - loss: 0.0114 - acc: 0.9968 - val_loss: 0.0451 - val_acc: 0.9861
Epoch 8/20
60000/60000 [==============================] - 26s 425us/step - loss: 0.0090 - acc: 0.9976 - val_loss: 0.0372 - val_acc: 0.9899
Epoch 9/20
60000/60000 [==============================] - 25s 421us/step - loss: 0.0066 - acc: 0.9980 - val_loss: 0.0429 - val_acc: 0.9868
Epoch 10/20
60000/60000 [==============================] - 25s 421us/step - loss: 0.0050 - acc: 0.9987 - val_loss: 0.0373 - val_acc: 0.9897
Epoch 11/20
60000/60000 [==============================] - 25s 420us/step - loss: 0.0038 - acc: 0.9990 - val_loss: 0.0380 - val_acc: 0.9900
Epoch 12/20
60000/60000 [==============================] - 25s 424us/step - loss: 0.0029 - acc: 0.9993 - val_loss: 0.0385 - val_acc: 0.9908
Epoch 13/20
60000/60000 [==============================] - 25s 420us/step - loss: 0.0022 - acc: 0.9994 - val_loss: 0.0408 - val_acc: 0.9904
Epoch 14/20
60000/60000 [==============================] - 25s 421us/step - loss: 0.0017 - acc: 0.9995 - val_loss: 0.0433 - val_acc: 0.9904
Epoch 15/20
60000/60000 [==============================] - 25s 421us/step - loss: 9.9203e-04 - acc: 0.9998 - val_loss: 0.0440 - val_acc: 0.9908
Epoch 16/20
60000/60000 [==============================] - 25s 420us/step - loss: 9.7643e-04 - acc: 0.9998 - val_loss: 0.0466 - val_acc: 0.9903
Epoch 17/20
60000/60000 [==============================] - 25s 421us/step - loss: 6.9404e-04 - acc: 0.9999 - val_loss: 0.0465 - val_acc: 0.9902
Epoch 18/20
60000/60000 [==============================] - 25s 421us/step - loss: 6.2156e-04 - acc: 0.9999 - val_loss: 0.0470 - val_acc: 0.9902
Epoch 19/20
60000/60000 [==============================] - 25s 421us/step - loss: 4.7134e-04 - acc: 0.9999 - val_loss: 0.0499 - val_acc: 0.9900
Epoch 20/20
60000/60000 [==============================] - 25s 423us/step - loss: 4.1294e-04 - acc: 0.9999 - val_loss: 0.0502 - val_acc: 0.9902
10000/10000 [==============================] - 1s 132us/step
Test loss: 0.0502108899755
Test accuracy: 0.9902


![Acc history](mnist_study/image/01_plt_acc_history.png)

![Loss history](mnist_study/image/01_plt_loss_history.png)


## 考察

学習結果のグラフを見ると、訓練データに対する結果と validationデータに対する乖離がある
過学習を起こしているようだ.  
Dropoutを使うと過学習を防げるようなので、試して見る


言葉の整理
* lossは損失
* accは精度  
* val_lossはバリデーションデータに対する損失
* val_accはバリデーションデータに対する精度


## 次回のポイント

過学習を防ぐためにDroputを入れて見る

## その他

初め作成した時に以下のエラーになった
```
ValueError: Error when checking target: expected dense_2 to have 4 dimensions, but got array with shape (60000, 10)
```

解決の参考にしたのは以下のページ
[stackoverflow](https://stackoverflow.com/questions/47050571/valueerror-error-when-checking-target-expected-dense-2-to-have-4-dimensions-b)

The message says that y_train is not compatible with the model's output.
Your model is outputting (None, width, height, 1). 
You should add a Flatten() layer after the convolution to make the data have only 2 dimensions from this point on.


原因はFlattenを入れていなかったため。  
どこにも書いていないので若干ハマった


