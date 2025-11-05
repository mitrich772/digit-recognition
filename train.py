from data_utils import load_datasets
from models import model_a, model_b
import tensorflow as tf, os

# Настройка GPU
print(tf.__version__)
print(tf.config.list_physical_devices('GPU'))
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print("GPU используется:", gpus[0])
    except RuntimeError as e:
        print("Ошибка настройки GPU:", e)
else:
    print("GPU не найден, используется CPU.")

# Основные параметры
os.makedirs("models", exist_ok=True)
EPOCHS = 6

mnist_train, mnist_test, emnist_train, emnist_test = load_datasets()

# Обучение 4 моделей
configs = [
    ("model_a", "mnist", model_a, mnist_train, mnist_test),
    ("model_a", "emnist", model_a, emnist_train, emnist_test),
    ("model_b", "mnist", model_b, mnist_train, mnist_test),
    ("model_b", "emnist", model_b, emnist_train, emnist_test),
]

for name, dataset, builder, train_data, test_data in configs:
    print(f"\nОбучение {name.upper()} на {dataset.upper()}...")
    model = builder()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_data, validation_data=test_data, epochs=EPOCHS)
    path = f"models/{name}_{dataset}.keras"
    model.save(path)
    print(f"Сохранено: {path}")

print("\nВсе 4 модели обучены и сохранены.")

