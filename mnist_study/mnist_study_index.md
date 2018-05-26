# KerasでMNISTをCNNで解く

## ゼロから作るDeep LearningのCNNをKERASで実装する

最終的なコードは以下のようになった。  
(KerasのCNNのサンプルを参考にしている)

## 環境
```
>>> import keras
Using TensorFlow backend.
>>> print(keras.__version__)
2.1.5
>>> 
```

## 内容
ネットワークは以下の形
```
画像 -> 1.Conv -> ReLU -> 2.Pooling -> 3.Affine -> ReLU -> 4.Affine -> Softmax
```

#### 1.Conv
畳み込み層, Filter:30, Filter Size:(5,5), Pading:0, Strides:1

#### 2.Pooling
Maxプーリング

#### 3.Affine
100層の隠れ層(全結合層)

#### 4.Affine
出力層10層の全結合層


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

## 考察
結果的にDroputを追加すると学習がどうのように変化するのか確かめる事になった。  
結果は以下の通り。  

(上から順番にDroputなし, 1つ, 2つ)

認識率

![acc history](mnist_study/image/01_plt_acc_history.png)
![acc history](mnist_study/image/02_plt_acc_history.png)
![acc history](mnist_study/image/03_plt_acc_history.png)

損失

![loss history](mnist_study/image/01_plt_loss_history.png)
![loss history](mnist_study/image/02_plt_loss_history.png)
![loss history](mnist_study/image/03_plt_loss_history.png)

Droputを入れた方が、学習データに対する学習を抑えることができているが、今回のパターンでは最終的な汎用性にはあまり影響がなかった。  
(テストデータに対する認識率はDroputを入れない方が高かった)  


## 履歴

[1. とりあえず組んでみた](01_mnist_basic)  
[2. Dropoutを追加して過学習を防げるか確認](02_mnist_basic)  
[3. Dropoutをさらに追加して確認して見る](03_mnist_basic)  



