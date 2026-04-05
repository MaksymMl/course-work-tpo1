import matplotlib.pyplot as plt
import numpy as np

cores = np.array([1, 2, 4, 8, 16, 20])
speedup = np.array([1.0000, 1.6837, 2.7512, 3.6952, 3.7566, 3.7298])

plt.figure(figsize=(10, 6))

plt.plot(cores, speedup, marker='o', linestyle='-', color='teal', linewidth=2, markersize=8)

plt.title('Масштабованість паралельного алгоритму (N = 500)', fontsize=14, pad=15)
plt.xlabel('Кількість робочих процесів (P)', fontsize=12)
plt.ylabel('Коефіцієнт прискорення (S)', fontsize=12)
plt.xticks(cores)
plt.grid(True, linestyle='--', alpha=0.7)

for i, txt in enumerate(speedup):
    plt.annotate(f"{txt:.2f}", (cores[i], speedup[i]), textcoords="offset points", xytext=(0, 12), ha='center', fontsize=10)

plt.savefig('scaling.png', dpi=300, bbox_inches='tight')
print("Графік масштабованості збережено у файл scaling.png")
