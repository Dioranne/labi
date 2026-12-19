"""Лабораторная №5. Криушинский Д.М. · УПАСбд-41 · Вариант 15."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
SEED = 15
COLS = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]


def experiment(x):
    rows, labels = [], []
    for k in range(2, 9):
        models = {
            "KMeans": KMeans(n_clusters=k, n_init=30, random_state=SEED),
            "Ward": AgglomerativeClustering(n_clusters=k, linkage="ward"),
            "Average": AgglomerativeClustering(n_clusters=k, linkage="average"),
            "GMM": GaussianMixture(n_components=k, covariance_type="full",
                                   n_init=10, max_iter=500, random_state=SEED),
        }
        for name, model in models.items():
            group = model.fit_predict(x)
            sizes = np.bincount(group, minlength=k)
            rows.append(dict(method=name, k=k, smallest=int(sizes.min()),
                             silhouette=silhouette_score(x, group),
                             DB=davies_bouldin_score(x, group),
                             CH=calinski_harabasz_score(x, group)))
            labels.append(group + 1)
    scores = pd.DataFrame(rows)
    # Отдельные выбросы не считаем полезными клиентскими сегментами.
    scores["eligible"] = scores.smallest >= 0.05 * len(x)
    best = scores.loc[scores.eligible, "silhouette"].idxmax()
    return scores, scores.loc[best], labels[best]


def draw(scores, best, groups, coords, variance):
    colors = ["#086b88", "#c45320", "#7655a4", "#228557"]
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for color, (name, part) in zip(colors, scores.groupby("method", sort=False)):
        ax.plot(part.k, part.silhouette, "-", label=name, color=color, lw=2)
        for row in part.itertuples():
            ax.scatter(row.k, row.silhouette, color=color, s=52,
                       marker="o" if row.eligible else "x", zorder=3)
    ax.scatter(best.k, best.silhouette, s=200, facecolors="none", edgecolors="#222", zorder=4)
    ax.set(title="Качество кластеризации • × — группа меньше 5%, обводка — выбор",
           ylabel="Средний силуэт", xlabel="Число кластеров")
    ax.grid(alpha=0.2)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.savefig(ROOT / "comparison.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for i in np.unique(groups):
        points = coords[groups == i]
        ax.scatter(*points.T, s=26, alpha=0.72, color=plt.get_cmap("tab10")(int(i)-1),
                   label=f"Группа {i} • {len(points)} клиентов")
    ax.set(title=f"Покупательские профили • {best.method}, k = {int(best.k)}",
           xlabel=f"Компонента 1 ({variance[0]:.1%})", ylabel=f"Компонента 2 ({variance[1]:.1%})")
    ax.legend()
    ax.grid(alpha=0.18)
    fig.savefig(ROOT / "clusters.png", dpi=150)


def main():
    data = pd.read_csv(ROOT / "wholesale.csv")
    assert len(data) == 440 and not data.isna().any().any()
    # Снижаем влияние крупных закупок, затем приводим признаки к единому масштабу.
    x = StandardScaler().fit_transform(np.log1p(data[COLS]))
    scores, best, groups = experiment(x)
    data["cluster"] = groups
    profile = data.groupby("cluster")[COLS].median()
    profile.insert(0, "customers", data.groupby("cluster").size())
    profile["retail"] = data.Channel.eq(2).groupby(groups).sum()
    profile["horeca"] = profile.customers - profile.retail
    for name, frame in [("experiments", scores), ("customers", data),
                        ("profiles", profile.reset_index())]:
        frame.to_csv(ROOT / (name + ".csv"), index=False)
    print(scores.round(4).to_string(index=False))
    print(f"Выбран {best.method}, k = {best.k}, силуэт = {best.silhouette:.4f}")
    print(profile.to_string())
    # PCA используется только для визуализации после выбора модели.
    pca = PCA(n_components=2, svd_solver="full")
    coords = pca.fit_transform(x)
    draw(scores, best, groups, coords, pca.explained_variance_ratio_)
    plt.show()


if __name__ == "__main__":
    main()
