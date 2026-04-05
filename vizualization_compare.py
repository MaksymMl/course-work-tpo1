import matplotlib.pyplot as plt
import numpy as np

sizes = np.array([50, 100, 200, 300, 500])
seq_times = np.array([2.7852, 6.9411, 19.5665, 40.6990, 107.6494])
par_times = np.array([3.7083, 6.0967, 11.4044, 17.5027, 31.1404])

plt.figure(figsize=(10, 6))

plt.plot(sizes, seq_times, marker='o', linestyle='-', color='red', linewidth=2, label='Послідовний алгоритм')
plt.plot(sizes, par_times, marker='s', linestyle='-', color='green', linewidth=2, label='Паралельний алгоритм (Pool)')

plt.title('Порівняння швидкодії послідовного та паралельного алгоритмів', fontsize=14, pad=15)
plt.xlabel('Кількість занять (N)', fontsize=12)
plt.ylabel('Час виконання, секунди', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=12)

plt.savefig('comparison.png', dpi=300, bbox_inches='tight')
print("Графік успішно збережено у файл comparison.png")
