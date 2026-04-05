import matplotlib.pyplot as plt
import numpy as np

sizes = np.array([50, 100, 200, 300, 400, 500])
times = np.array([2.950184, 8.531974, 28.582474, 43.552568, 69.359755, 105.599597])

k = times[-1] / (sizes[-1] ** 2)

sizes_smooth = np.linspace(sizes[0], sizes[-1], 100)
theoretical_times_smooth = k * (sizes_smooth ** 2)

plt.figure(figsize=(10, 6))

plt.plot(sizes, times, marker='o', linestyle='-', color='b', linewidth=2, label='Реальний час виконання')

plt.plot(sizes_smooth, theoretical_times_smooth, linestyle='--', color='r', linewidth=2, label='Теоретична складність $O(N^2)$')

plt.title('Швидкодія послідовного генетичного алгоритму', fontsize=14, pad=15)
plt.xlabel('Кількість занять (N)', fontsize=12)
plt.ylabel('Час виконання, секунди', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=12)

plt.savefig('benchmark1.png', dpi=300, bbox_inches='tight')
print("Графік успішно збережено у файл benchmark.png")
