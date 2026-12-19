import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ---------- 1. Генерация CSV ----------
# 31 точка -> 0 попадёт ровно в массив
x1 = np.linspace(-2, 2, 31)
x2 = np.linspace(-5, 5, 31)
X1, X2 = np.meshgrid(x1, x2)
X1, X2 = X1.ravel(), X2.ravel()

Y = X1**6 + X2**2 + X1**3 + 4*X2 + 5   # вариант 13

df = pd.DataFrame({'x1': X1, 'x2': X2, 'y': Y})
df.to_csv('lab02_data.csv', index=False)
print("Строк:", len(df))

# ---------- 2. Графики ----------
data = pd.read_csv('lab02_data.csv')

# --- y(x1) при x2 = 0 ---
x2_const = 0.0
subset = data[np.isclose(data['x2'], x2_const)].sort_values('x1')
print(f"Точек для x2={x2_const}: {len(subset)}")

plt.figure(figsize=(8, 5))
plt.plot(subset['x1'], subset['y'], 'b-', linewidth=2)
plt.scatter(subset['x1'], subset['y'], color='red', s=25, zorder=5)
plt.title(f'y(x1), x2 = {x2_const}')
plt.xlabel('x1'); plt.ylabel('y'); plt.grid(True)
plt.show()

# --- y(x2) при x1 = 0 ---
x1_const = 0.0
subset = data[np.isclose(data['x1'], x1_const)].sort_values('x2')
print(f"Точек для x1={x1_const}: {len(subset)}")

plt.figure(figsize=(8, 5))
plt.plot(subset['x2'], subset['y'], 'g-', linewidth=2)
plt.scatter(subset['x2'], subset['y'], color='red', s=25, zorder=5)
plt.title(f'y(x2), x1 = {x1_const}')
plt.xlabel('x2'); plt.ylabel('y'); plt.grid(True)
plt.show()

# ---------- 3. Статистика ----------
print(data[['x1', 'x2', 'y']].describe().loc[['mean', 'min', 'max']])

# ---------- 4. Фильтр ----------
mx1, mx2 = data['x1'].mean(), data['x2'].mean()
filtered = data[(data['x1'] < mx1) | (data['x2'] < mx2)]
filtered.to_csv('lab02_filtered.csv', index=False)
print(f"Отфильтровано {len(filtered)} из {len(data)}")

# ---------- 5. 3D ----------
x1g = np.linspace(-2, 2, 60)
x2g = np.linspace(-5, 5, 60)
X1g, X2g = np.meshgrid(x1g, x2g)
Yg = X1g**6 + X2g**2 + X1g**3 + 4*X2g + 5

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X1g, X2g, Yg, cmap='viridis', edgecolor='none')
ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_zlabel('y')
ax.set_title('y = x1^6 + x2^2 + x1^3 + 4*x2 + 5')
fig.colorbar(surf, shrink=0.5, aspect=10)
plt.show()