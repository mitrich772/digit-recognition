import tensorflow as tf

def model_a():
    # Вход 28x28, 1 канал (ч/б)
    inp = tf.keras.Input(shape=(28,28,1))
    # Первый сверточный слой: 32 фильтра 3x3, активация ReLU
    x = tf.keras.layers.Conv2D(32,3,activation='relu')(inp)
    # Снижение размерности через max pooling 2x2
    x = tf.keras.layers.MaxPool2D()(x)
    # Второй сверточный слой: 64 фильтра 3x3, ReLU
    x = tf.keras.layers.Conv2D(64,3,activation='relu')(x)
    # Ещё одно уменьшение размерности
    x = tf.keras.layers.MaxPool2D()(x)
    # Разворачивание признаков в вектор
    x = tf.keras.layers.Flatten()(x)
    # Полносвязный слой на 128 нейронов
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    # Выход: 10 нейронов, softmax для вероятностей цифр 0–9
    out = tf.keras.layers.Dense(10, activation='softmax')(x)
    # Сборка модели
    return tf.keras.Model(inp, out)

def model_b():
    # Вход тот же
    inp = tf.keras.Input(shape=(28,28,1))
    # Первый сверточный слой с padding="same" — сохраняет размер изображения
    x = tf.keras.layers.Conv2D(32,3,padding="same")(inp)
    # Нормализация для стабильности обучения
    x = tf.keras.layers.BatchNormalization()(x)
    # Активация ReLU отдельно после нормализации
    x = tf.keras.layers.Activation("relu")(x)
    # Второй сверточный слой, больше фильтров
    x = tf.keras.layers.Conv2D(64,3,padding="same",activation="relu")(x)
    # Пулинг снижает размер карты признаков
    x = tf.keras.layers.MaxPool2D()(x)
    # Dropout 0.3 — регуляризация, уменьшает переобучение
    x = tf.keras.layers.Dropout(0.3)(x)
    # Преобразование в вектор
    x = tf.keras.layers.Flatten()(x)
    # Более крупный полносвязный слой (256 нейронов)
    x = tf.keras.layers.Dense(256,activation="relu")(x)
    # Ещё один Dropout (0.4)
    x = tf.keras.layers.Dropout(0.4)(x)
    # Выход softmax для 10 классов
    out = tf.keras.layers.Dense(10,activation="softmax")(x)
    return tf.keras.Model(inp,out)
