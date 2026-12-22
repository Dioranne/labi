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

ROOT = Path(__file__).resolve().parent if globals().get("__file__") else Path.cwd()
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
    source = ROOT / "wholesale.csv"
    if not source.exists():
        # При вставке кода в браузер отдельного CSV обычно нет.
        import base64
        import zlib
        source.write_bytes(zlib.decompress(base64.b64decode(CSV_BACKUP)))
    data = pd.read_csv(source)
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


# Сжатая копия wholesale.csv для автономного запуска без интернета.
CSV_BACKUP = b"""
eNpNm8uuLtlRhOd+lhqs+2UMghES4gVQyzqyLaw26vYEnp74InMdM9ndZ+/6q1blJTIyMv9/+vMvv/7646/ff/z401/+9uv3
L7/9+P3P37/95a//9f3rb3/744/f/ke/+tv//vj1++cff//x259+/Pr33//z33/57x+/6Rd//csff/n99x+//qF9/attrfvd
Nde356pfq+Nra4+v9n58xS5zf/fU8t25zlf30m/b1Uf3Xr5i9dm/c8r59jr6+Cjz67PqjmeMP1Se0tuaX613faO1+q1RxjfL
1j1OPKW1Vec3hx6z6z1fv/qnnrC/Wc/0JXdUPabNq1+19a21dMHVVWPWfBd+3+u937p7fuMU/WsU3TbusOe+39Br6F66svLq
ves8ba7lg867+tfXON+qt+mwHII3mSVetRR9rhZe/5xT9f86z+a6Vm68Su862RyFA11ZcoyiI9zN28oePqmOxX2a/jqb/j0a
p+RwO+6hp8oHTS+jy3Tur539dZ4o08fr6m3r/laT3eu4R78qssbaMusqLS4Za2I4jK/z8WHsPo8+vE64pjRdUqse149M0a+8
vXSuGrfQ34ucKxtgXr1w58w8s5wSNjtb3qic8XZ5qMuou+i1d9ijnlXk8t5kgFLknNYUIG0vvVA91ffYW75qcg2HHR+OaXK8
zpqu3VMGk6NlIr2cbiQbN2JBh4oYm1M3PFvvWBREil5ZUUEw1/Wfe9UTv3plsjEI+aF3aF0GHb2HV9rq295vxGOpBNoc/F0n
X/LTi9QhE23u1reCpBGqY8gBc79XXrpe0dMVzfMSG3pMUUTM7cPcoxC/pNvRj16n/m80ma6HTwZnPbq+l0EcTyxHJvjuoyoR
Whnkmu6+CcLzycrybSsRyKOXg5f1sbbKxf2FwJWJWj5ETlWersrv+YNCgE/Iv01Z4GuUlI33l0eFB3qm7nkUD1cp6b9XuZVo
1gfPkUfklat/CAHi73c3eWzrT7uTs1UW0SMJnjzFxJt3ExUrEm7guRsZu/RA5UV1zlUMhFV1y77yAXdO/iXjjwY66XmHG60W
4CTbglpF4SEjDLLw6g3WVCIrx8KgkydMPluVP4CCEEQfGOkQISOwo0ddB1/RTwUers9zjMLJBSZ6W/By2qxy3jwrMVChJ3Qq
CozJvVvBolMh2k55uXYmETMBNcJDPpIJLkGfSGsnElH9KoT24VE69o4bXJ1egO1MG0oF4ak+KoesMKciqBLaQz6us1cQSR8A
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
B6ua7Q//B2OQ8wk=
"""

if __name__ == "__main__":
    main()

# Источник данных
# Cardoso, M. (2013). [Wholesale customers, UCI Machine Learning Repository](https://doi.org/10.24432/C5030X). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Копия CSV](https://github.com/xubo245/SparkLearning/blob/8f827dc14f74a121d5370a49df1d3d66ef7ceb16/file/data/mllib/input/kmeans/Wholesale%20customers%20data.csv). Для локального запуска файл переименован в wholesale.csv.
