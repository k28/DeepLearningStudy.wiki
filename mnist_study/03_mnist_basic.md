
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

# Softmaxの前にもDropoutを追加する
model.add(Dropout(0.25))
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
plt.savefig("plt_acc_history.png")

df[["loss", "val_loss"]].plot(linewidth=2)
plt.savefig("plt_loss_history.png")

score = model.evaluate(x_test, y_test)
print("Test loss:", score[0])
print("Test accuracy:", score[1])
```

## 結果
```
60000/60000 [==============================] - 31s 509us/step - loss: 0.1876 - acc: 0.9422 - val_loss: 0.0601 - val_acc: 0.9805
Epoch 2/20
60000/60000 [==============================] - 27s 457us/step - loss: 0.0757 - acc: 0.9769 - val_loss: 0.0443 - val_acc: 0.9850
Epoch 3/20
60000/60000 [==============================] - 27s 453us/step - loss: 0.0569 - acc: 0.9824 - val_loss: 0.0382 - val_acc: 0.9870
Epoch 4/20
60000/60000 [==============================] - 27s 452us/step - loss: 0.0477 - acc: 0.9859 - val_loss: 0.0334 - val_acc: 0.9876
Epoch 5/20
60000/60000 [==============================] - 27s 451us/step - loss: 0.0423 - acc: 0.9867 - val_loss: 0.0318 - val_acc: 0.9887
Epoch 6/20
60000/60000 [==============================] - 27s 451us/step - loss: 0.0380 - acc: 0.9885 - val_loss: 0.0298 - val_acc: 0.9894
Epoch 7/20
60000/60000 [==============================] - 27s 453us/step - loss: 0.0338 - acc: 0.9894 - val_loss: 0.0307 - val_acc: 0.9900
Epoch 8/20
60000/60000 [==============================] - 27s 449us/step - loss: 0.0311 - acc: 0.9903 - val_loss: 0.0312 - val_acc: 0.9896
Epoch 9/20
60000/60000 [==============================] - 27s 450us/step - loss: 0.0290 - acc: 0.9910 - val_loss: 0.0301 - val_acc: 0.9902
Epoch 10/20
60000/60000 [==============================] - 27s 450us/step - loss: 0.0275 - acc: 0.9917 - val_loss: 0.0289 - val_acc: 0.9907
Epoch 11/20
60000/60000 [==============================] - 27s 454us/step - loss: 0.0259 - acc: 0.9923 - val_loss: 0.0277 - val_acc: 0.9904
Epoch 12/20
60000/60000 [==============================] - 27s 450us/step - loss: 0.0250 - acc: 0.9923 - val_loss: 0.0285 - val_acc: 0.9912
Epoch 13/20
60000/60000 [==============================] - 27s 450us/step - loss: 0.0234 - acc: 0.9923 - val_loss: 0.0320 - val_acc: 0.9900
Epoch 14/20
60000/60000 [==============================] - 27s 450us/step - loss: 0.0225 - acc: 0.9927 - val_loss: 0.0300 - val_acc: 0.9910
Epoch 15/20
60000/60000 [==============================] - 27s 450us/step - loss: 0.0219 - acc: 0.9931 - val_loss: 0.0299 - val_acc: 0.9909
Epoch 16/20
60000/60000 [==============================] - 27s 450us/step - loss: 0.0211 - acc: 0.9930 - val_loss: 0.0320 - val_acc: 0.9913
Epoch 17/20
60000/60000 [==============================] - 27s 450us/step - loss: 0.0207 - acc: 0.9939 - val_loss: 0.0272 - val_acc: 0.9914
Epoch 18/20
60000/60000 [==============================] - 27s 449us/step - loss: 0.0198 - acc: 0.9936 - val_loss: 0.0305 - val_acc: 0.9907
Epoch 19/20
60000/60000 [==============================] - 27s 456us/step - loss: 0.0205 - acc: 0.9932 - val_loss: 0.0332 - val_acc: 0.9899
Epoch 20/20
60000/60000 [==============================] - 27s 457us/step - loss: 0.0189 - acc: 0.9940 - val_loss: 0.0328 - val_acc: 0.9901
10000/10000 [==============================] - 1s 129us/step
Test loss: 0.032796987585
Test accuracy: 0.9901
```

![acc history](mnist_study/image/03_plt_acc_history.png)
![loss history](mnist_study/image/03_plt_loss_history.png)


## 考察

過学習を防ぐことができた。  
損失を防ぐこともできているがテストに対する認識率もDropoutを入れる前の方が高いように感じる。  

ゼロから作るDeep LearningのCNNの実装はこれで完了とする。  
パラメーターを変えて認識率をあげる実験は他の機械に行う

## 次回のポイント


## その他


