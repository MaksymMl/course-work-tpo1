import matplotlib.pyplot as plt
import numpy as np

sizes = np.array([50, 100, 200, 300, 500])
seq_times = np.array([2.7852, 6.9411, 19.5665, 40.6990, 107.6494])
par_times = np.array([3.7083, 6.0967, 11.4044, 17.5027, 31.1404])

speedups = seq_times / par_times

plt.figure(figsize=(10, 6))

plt.plot(sizes, speedups, marker='D', linestyle='-', color='purple', linewidth=2, markersize=8, label='Отримане прискорення (S)')

plt.axhline(y=1.0, color='gray', linestyle='--', label='Без прискорення (S=1)')

plt.title('Коефіцієнт прискорення паралельного алгоритму', fontsize=14, pad=15)
plt.xlabel('Кількість занять (N)', fontsize=12)
plt.ylabel('Прискорення (T_seq / T_par)', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.8)
plt.legend(fontsize=12)

for i, txt in enumerate(speedups):
    plt.annotate(f"{txt:.2f}", (sizes[i], speedups[i]), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=10)

plt.savefig('speedup.png', dpi=300, bbox_inches='tight')
print("Графік успішно збережено у файл speedup.png")
