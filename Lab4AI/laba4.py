"""Лабораторная №4. Вариант 15. Криушинский Д.М., УПАСбд-41."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parent
SEED = 15
RATES = [0.001, 0.01, 0.1]
ALPHAS = [0.0001, 0.01, 1.0]


def split(data):
    # Один и тот же вектор признаков не должен попасть в разные части.
    x = data.drop(columns="Result").to_numpy(dtype=float)
    y = data["Result"].to_numpy()
    assert x.shape == (11055, 30) and set(y) == {-1, 1}
    assert np.isfinite(x).all()
    groups, ids = np.unique(x, axis=0, return_inverse=True)
    order = np.random.default_rng(SEED).permutation(len(groups))
    a, b = int(len(order)*0.6), int(len(order)*0.8)
    parts = []
    for group in (order[:a], order[a:b], order[b:]):
        mask = np.isin(ids.ravel(), group)
        parts.append((x[mask], y[mask]))
    return parts


def network(solver, rate, alpha):
    common = dict(hidden_layer_sizes=(32,), activation="relu", solver=solver,
                  alpha=alpha, random_state=SEED, max_iter=300, tol=0.0001)
    if solver != "lbfgs":
        common.update(learning_rate_init=rate, batch_size=128)
    return MLPClassifier(**common)


def experiment(train, valid):
    x, y = train
    xv, yv = valid
    rows = []
    def test(name, solver, rate, alpha, model):
        model.fit(x, y)
        rows.append(dict(model=name, solver=solver, rate=rate, alpha=alpha,
                         train=model.score(x, y), validation=model.score(xv, yv),
                         iterations=int(model.n_iter_)))

    for alpha in ALPHAS:
        for rate in RATES:
            test("Perceptron", "perceptron", rate, alpha,
                 Perceptron(eta0=rate, penalty="l2", alpha=alpha,
                            max_iter=1000, random_state=SEED))
            for solver in ("adam", "sgd"):
                test("MLP", solver, rate, alpha, network(solver, rate, alpha))
        # У L-BFGS нет настраиваемого начального шага learning_rate_init.
        test("MLP", "lbfgs", None, alpha, network("lbfgs", None, alpha))
    return pd.DataFrame(rows)


def final_test(table, train, valid, test):
    x = np.vstack([train[0], valid[0]])
    y = np.concatenate([train[1], valid[1]])
    scaler = StandardScaler().fit(x)
    rows = []
    for name in ("Perceptron", "MLP"):
        sub = table[table.model == name]
        best = sub.loc[sub.validation.idxmax()]
        if name == "MLP":
            model = network(best.solver, best.rate, best.alpha)
        else:
            model = Perceptron(eta0=best.rate, penalty="l2", alpha=best.alpha,
                               max_iter=1000, random_state=SEED)
        model.fit(scaler.transform(x), y)
        pred = model.predict(scaler.transform(test[0]))
        truth = test[1]
        rows.append(dict(model=name, solver=best.solver, rate=best.rate, alpha=best.alpha,
                         validation=best.validation, accuracy=accuracy_score(truth, pred),
                         recall=recall_score(truth, pred, pos_label=-1),
                         f1=f1_score(truth, pred, pos_label=-1),
                         matrix=confusion_matrix(truth, pred, labels=[-1, 1]).tolist()))
    return pd.DataFrame(rows)


def plots(table, final):
    colors = ["#20648a", "#be5429", "#13816e", "#7550a4"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    for ax, col, label in zip(axes, ["rate", "alpha"], ["Шаг обучения", "Регуляризация α"]):
        for solver, color in zip(["perceptron", "adam", "sgd", "lbfgs"], colors):
            sub = table[table.solver == solver]
            curve = sub.groupby(col).validation.max()
            if len(curve):
                ax.plot(curve.index, curve * 100, "o-", label=solver, color=color, lw=2)
        ax.set(xscale="log", xlabel=label, ylabel="Лучшая accuracy на валидации, %")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(ROOT / "parameters.png", dpi=150)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    for ax, row in zip(axes, final.itertuples()):
        mat = np.array(row.matrix)
        ax.imshow(mat, cmap="Blues", vmin=0)
        for (i, j), count in np.ndenumerate(mat):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=16,
                    color="white" if count > mat.max()/2 else "#17324d")
        labels = ["Фишинг", "Легитимный"]
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set(xlabel="Прогноз", ylabel="Истинный класс",
               title=f"{row.model} • {row.accuracy:.2%}")
    fig.savefig(ROOT / "confusion.png", dpi=150)


def main():
    train, valid, test = split(pd.read_csv(ROOT / "phishing.csv"))
    sizes = [len(part[1]) for part in (train, valid, test)]
    print("Обучение, валидация, тест:", sizes)
    scaler = StandardScaler().fit(train[0])
    table = experiment((scaler.transform(train[0]), train[1]),
                       (scaler.transform(valid[0]), valid[1]))
    final = final_test(table, train, valid, test)
    for name, frame in [("experiments", table), ("results", final)]:
        frame.to_csv(ROOT / (name + ".csv"), index=False)
        print(frame.round(5).to_string(index=False))
    plots(table, final)
    winner = final.loc[final.accuracy.idxmax()]
    print(f"Максимальная тестовая accuracy: {winner.model} — {winner.accuracy:.2%}")
    plt.show()


if __name__ == "__main__":
    main()

# Источник данных
# Mohammad, R. & McCluskey, L. (2012). [Phishing Websites, UCI](https://doi.org/10.24432/C51W2X). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Копия ARFF](https://github.com/LinjianLi/bayesian-network/tree/bd5dc4b586da279a7464b8e238990fea1a34d43b/data/dataset/Phishing). Части 1/10 и 9/10 объединены и преобразованы в CSV. Метки и значения признаков сохранены.
