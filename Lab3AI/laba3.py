"""Лабораторная работа №3. Линейная регрессия. Криушинский Д.М., УПАСбд-41."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent
FEATURES = ["SP", "DAX", "FTSE", "NIKKEI", "BOVESPA", "EU", "EM"]


# 1. Ручное разделение по времени. Первые 80% идут на обучение.
def split(x, y):
    border = len(y) * 4 // 5
    return x[:border], x[border:], y[:border], y[border:]


def load_data():
    data = pd.read_csv(ROOT / "istanbul.csv", parse_dates=["date"])
    data = data.sort_values("date")
    if data["date"].duplicated().any() or data.isna().any().any():
        raise ValueError("Проверьте пропуски и повторяющиеся даты")
    # ISE_USD не используем: это тот же индекс в другой валюте.
    return data[FEATURES].to_numpy(), data["ISE_TL"].to_numpy()


def polynomial(degree):
    return make_pipeline(StandardScaler(),
                         PolynomialFeatures(degree, include_bias=False),
                         LinearRegression())


def ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


# 2–3. Все преобразования обучаются только на обучающей части.
def evaluate(model, parts):
    x_train, x_test, y_train, y_test = parts
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    return {
        "R2_train": r2_score(y_train, model.predict(x_train)),
        "R2_test": r2_score(y_test, prediction),
        "MAE": mean_absolute_error(y_test, prediction),
        "RMSE": np.sqrt(mean_squared_error(y_test, prediction)),
    }


def experiment(factory, grid, parts):
    # Контрольный отрезок берём из конца обучающей выборки.
    inner = split(parts[0], parts[2])
    scores = [evaluate(factory(v), inner)["R2_test"] for v in grid]
    best = grid[np.argmax(scores)]
    # Тест нужен для графиков и итоговой оценки, не для подбора.
    results = pd.DataFrame([evaluate(factory(v), parts) for v in grid], index=grid)
    results["R2_validation"] = scores
    return best, results


def plot_scores(table, best, title, xlabel, filename, log=False):
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for col, label, color in [("R2_train", "Обучение", "#15658d"),
                              ("R2_test", "Тест", "#c64d23")]:
        ax.plot(table.index, table[col], "o-", lw=2, ms=5, label=label, color=color)
    if log:
        ax.set_xscale("log")
    else:
        ax.set_xticks(table.index)
        if table["R2_test"].min() < -2:
            ax.set_yscale("symlog", linthresh=1)
            ax.set_yticks([-100, -10, -1, 0, 0.5, 1], labels=["−100", "−10", "−1", "0", "0.5", "1"])
            ax.annotate(f'{table.iloc[-1]["R2_test"]:.2f}', (table.index[-1], table.iloc[-1]["R2_test"]),
                        xytext=(-45, 6), textcoords="offset points")
    ax.axvline(best, ls="--", color="#64748b", label=f"Выбор по валидации: {best:g}")
    ax.set(title=title, xlabel=xlabel, ylabel="Коэффициент детерминации R²")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    fig.savefig(ROOT / filename, dpi=160)


def main():
    parts = split(*load_data())
    print("Обучение:", len(parts[0]), "Тест:", len(parts[1]))
    linear = evaluate(LinearRegression(), parts)
    print("Линейная регрессия:")
    print(pd.Series(linear).round(6))

    # 4. Зависимость R² от степени полинома.
    degree, poly = experiment(polynomial, range(1, 5), parts)
    # 5. L2-регуляризация. 17 значений от 0.0001 до 10000.
    alpha, reg = experiment(ridge, np.logspace(-4, 4, 17), parts)
    for name, table, best in [("degree", poly, degree), ("alpha", reg, alpha)]:
        table.index.name = name
        print(table.round(6))
        print(f"Выбрано {name} = {best:g}")
        table.to_csv(ROOT / f"{name}_metrics.csv", float_format="%.9f")

    plot_scores(poly, degree, "Полиномиальная регрессия", "Степень полинома", "degree.png")
    plot_scores(reg, alpha, "Регрессия Ridge", "Коэффициент регуляризации α", "ridge.png", True)
    plt.show()


if __name__ == "__main__":
    main()

# Источник данных
# Oguz Akbilgic (2013). [Istanbul Stock Exchange, UCI](https://doi.org/10.24432/C54P4J). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Копия CSV](https://github.com/rtaormina/ELM_MatlabClass/blob/e98aef8d9115b485670f3f670be43e4acb7d37b0/data_akbilgic.csv). Даты приведены к формату ГГГГ-ММ-ДД, одноимённые колонки ISE получили обозначения валют.
