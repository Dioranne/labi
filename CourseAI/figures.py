"""Графики курсовой работы. Выполнять после experiment.py."""
from experiment import load, MODES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

train, (x, y) = load()
df = pd.read_csv("history.csv")
cm = np.loadtxt("confusion.csv", delimiter=",", dtype=int)
pred = np.load("probabilities.npy").argmax(1)
colors = ["#b14831", "#006a7a", "#7552a0", "#1766ad"]
names = ["Сигмоида / Xavier", "tanh / Xavier", "ReLU / Xavier", "ReLU / He"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})


def save(name):
    plt.savefig(name + ".png", dpi=180, bbox_inches="tight")
    plt.close()


def digits(ids, name):
    fig, axes = plt.subplots(2, 5, figsize=(8, 3.6))
    for ax, i in zip(axes.flat, ids):
        ax.imshow(x[i].reshape(8, 8), cmap="Greys", vmin=0, vmax=1)
        title = str(y[i]) if name == "digits" else f"{y[i]} → {pred[i]}"
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    save(name)


digits([np.where(y == i)[0][0] for i in range(10)], "digits")
digits([np.where((y == i) & (pred != i))[0][0] for i in range(10)], "errors")
z = np.linspace(-5, 5, 401)
s = 1/(1+np.exp(-z))
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for a, d, name, color in zip([s, np.tanh(z), np.maximum(z, 0)],
        [s*(1-s), 1-np.tanh(z)**2, (z>0)*1.0],
        ["Сигмоида", "tanh", "ReLU"], colors):
    axes[0].plot(z, a, label=name, color=color, lw=2)
    axes[1].plot(z, d, color=color, lw=2)
for ax, title in zip(axes, ["Функция", "Производная"]):
    ax.set(title=title, xlabel="Вход нейрона")
    ax.grid(alpha=.22)
axes[0].legend()
fig.tight_layout()
save("functions")

for epoch in [0, 25]:
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for m, label, c in zip(MODES, names, colors):
        a = df[(df["mode"] == m) & (df.depth == 10) & (df.epoch == epoch)]
        cols = [f"g{i}" for i in range(1, 11)]
        ax.semilogy(range(1, 11), a[cols].median(), "o-", color=c, label=label)
    ax.set(xticks=range(1, 11), xlabel="Номер слоя от входа к выходу",
           ylabel="RMS градиента")
    ax.grid(alpha=.25)
    ax.legend(ncol=2, loc="lower right", fontsize=9)
    save("profile" + str(epoch))

for col, title in [("acc", "Доля верных ответов"), ("loss", "Потери")]:
    fig, ax = plt.subplots(figsize=(8, 4))
    for m, label, c in zip(MODES, names, colors):
        a = df[(df["mode"] == m) & (df.depth == 10)]
        avg = a.groupby("epoch")[col].mean()
        ax.plot(avg.index, avg, color=c, label=label, lw=2)
    ax.set(xlabel="Эпоха", ylabel=title)
    ax.grid(alpha=.22)
    ax.legend(ncol=2, fontsize=9, loc="center right")
    save(col)

fig, ax = plt.subplots(figsize=(7, 5.3))
ax.imshow(cm, cmap="Blues", vmin=0)
for (i, j), n in np.ndenumerate(cm):
    if n:
        ax.text(j, i, str(n), ha="center", va="center", fontsize=10,
                color="white" if i == j else "#122a47")
ax.set(xticks=range(10), yticks=range(10), xlabel="Ответ модели",
       ylabel="Истинная цифра")
save("matrix")
