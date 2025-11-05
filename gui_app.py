import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import tensorflow as tf

# Загрузка четырёх моделей
m_mnist_a = tf.keras.models.load_model("models/model_a_mnist.keras")
m_mnist_b = tf.keras.models.load_model("models/model_b_mnist.keras")
m_emnist_a = tf.keras.models.load_model("models/model_a_emnist.keras")
m_emnist_b = tf.keras.models.load_model("models/model_b_emnist.keras")

WIDTH, HEIGHT = 280, 280
root = tk.Tk()
root.title("Digit Recognition (4 Models)")

canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg="white")
canvas.grid(row=0, column=0, columnspan=4)

img = Image.new("L", (WIDTH, HEIGHT), 255)
draw = ImageDraw.Draw(img)
last = None


def motion(e):
    global last
    if last:
        canvas.create_line(last[0], last[1], e.x, e.y, fill="black", width=32, capstyle=tk.ROUND)
        draw.line([last[0], last[1], e.x, e.y], fill=0, width=18)
    last = (e.x, e.y)


def lift(e):
    global last
    last = None


def clear():
    global img, draw
    canvas.delete("all")
    img = Image.new("L", (WIDTH, HEIGHT), 255)
    draw = ImageDraw.Draw(img)
    for lbl in [lbl1, lbl2, lbl3, lbl4]:
        lbl.config(text="---")


def preprocess_mnist(im):
    im = im.resize((28, 28))
    im = ImageOps.invert(im)
    arr = np.array(im).astype("float32") / 255.0
    return arr.reshape(1, 28, 28, 1)


def preprocess_emnist(im):
    im = im.resize((28, 28))
    im = im.rotate(-90, expand=False)  # поворот для EMNIST
    im = ImageOps.mirror(im) # зеркалим
    im = ImageOps.invert(im)
    arr = np.array(im).astype("float32") / 255.0
    return arr.reshape(1, 28, 28, 1)


def predict():
    arr_mnist = preprocess_mnist(img)
    arr_emnist = preprocess_emnist(img)

    preds = [
        ("MNIST A", m_mnist_a.predict(arr_mnist, verbose=0)[0]),
        ("MNIST B", m_mnist_b.predict(arr_mnist, verbose=0)[0]),
        ("EMNIST A", m_emnist_a.predict(arr_emnist, verbose=0)[0]),
        ("EMNIST B", m_emnist_b.predict(arr_emnist, verbose=0)[0]),
    ]

    labels = [lbl1, lbl2, lbl3, lbl4]
    for (name, p), lbl in zip(preds, labels):
        d, c = np.argmax(p), np.max(p)
        lbl.config(text=f"{name}: {d} ({c:.2f})")


canvas.bind("<B1-Motion>", motion)
canvas.bind("<ButtonRelease-1>", lift)

btn_clear = tk.Button(root, text="Очистить", command=clear)
btn_clear.grid(row=1, column=0)

btn_predict = tk.Button(root, text="Предсказать", command=predict)
btn_predict.grid(row=1, column=1, columnspan=3)

lbl1 = tk.Label(root, text="MNIST A: ---"); lbl1.grid(row=2, column=0, columnspan=4)
lbl2 = tk.Label(root, text="MNIST B: ---"); lbl2.grid(row=3, column=0, columnspan=4)
lbl3 = tk.Label(root, text="EMNIST A: ---"); lbl3.grid(row=4, column=0, columnspan=4)
lbl4 = tk.Label(root, text="EMNIST B: ---"); lbl4.grid(row=5, column=0, columnspan=4)

root.mainloop()
