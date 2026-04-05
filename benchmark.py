from __future__ import annotations

import os
import random
import time

from algorithm import GeneticAlgorithm
from main import generate_mock_lessons
from models import Lesson
from parallel_algorithm import ParallelGeneticAlgorithm

ROOMS = list(range(10))
TIMESLOTS = list(range(40))
POP_SIZE = 50
MAX_GEN = 500
MUTATION_RATE = 0.2
CROSSOVER_RATE = 0.8
ITERATIONS = 5


def make_room_capacities(rng: random.Random) -> dict[int, int]:
    return {room_id: rng.randint(30, 120) for room_id in ROOMS}


def build_problem(size: int, seed: int) -> tuple[list[Lesson], dict[int, int]]:
    rng = random.Random(seed)
    room_capacities = make_room_capacities(rng)
    n_courses = max(3, size // 3)
    n_groups = max(2, size // 10 + 2)
    n_teachers = max(3, size // 8 + 3)
    lessons = generate_mock_lessons(
        n_lessons=size,
        n_courses=n_courses,
        n_groups=n_groups,
        n_teachers=n_teachers,
        rng=rng,
    )
    return lessons, room_capacities


def warmup_three_runs_n50() -> None:
    print("Warm-up: 3 прогони на N=50 (послідовний + паралельний)...")
    max_w = os.cpu_count() or 1
    for i in range(3):
        seed = random.randrange(2**31)
        lessons, caps = build_problem(50, seed)
        ga_rng = random.Random(seed)
        g_seq = GeneticAlgorithm(
            POP_SIZE,
            MAX_GEN,
            MUTATION_RATE,
            CROSSOVER_RATE,
            ROOMS,
            TIMESLOTS,
            caps,
            rng=ga_rng,
        )
        g_seq.run(lessons)
        ga_rng_p = random.Random(seed)
        g_par = ParallelGeneticAlgorithm(
            POP_SIZE,
            MAX_GEN,
            MUTATION_RATE,
            CROSSOVER_RATE,
            ROOMS,
            TIMESLOTS,
            caps,
            rng=ga_rng_p,
        )
        g_par.run(lessons, workers_count=max_w)
        print(f"  warm-up {i + 1}/3 готово")
    print()


def section1_speed_vs_size() -> None:
    sizes = [50, 100, 200, 300, 500]
    max_workers = os.cpu_count() or 1

    print("Порівняння швидкодії")
    print(f"Усереднення: 10 прогонів (окремо послідовний / паралельний), кількість потоків={max_workers}")
    print(
        "Розмір | Послідовний (с) | Паралельний (с) | Прискорення S",
        flush=True,
    )
    print("-" * 62, flush=True)

    for size in sizes:
        seq_times: list[float] = []
        for _ in range(ITERATIONS):
            seed = random.randrange(2**31)
            lessons, caps = build_problem(size, seed)
            g_s = GeneticAlgorithm(
                POP_SIZE,
                MAX_GEN,
                MUTATION_RATE,
                CROSSOVER_RATE,
                ROOMS,
                TIMESLOTS,
                caps,
                rng=random.Random(seed),
            )
            t0 = time.perf_counter()
            g_s.run(lessons)
            t1 = time.perf_counter()
            seq_times.append(t1 - t0)

        par_times: list[float] = []
        for _ in range(ITERATIONS):
            seed = random.randrange(2**31)
            lessons, caps = build_problem(size, seed)
            g_p = ParallelGeneticAlgorithm(
                POP_SIZE,
                MAX_GEN,
                MUTATION_RATE,
                CROSSOVER_RATE,
                ROOMS,
                TIMESLOTS,
                caps,
                rng=random.Random(seed),
            )
            t0 = time.perf_counter()
            g_p.run(lessons, workers_count=max_workers)
            t1 = time.perf_counter()
            par_times.append(t1 - t0)

        mean_s = sum(seq_times) / len(seq_times)
        mean_p = sum(par_times) / len(par_times)
        s_val = mean_s / mean_p if mean_p > 0 else float("inf")
        s_str = f"{s_val:.4f}" if s_val != float("inf") else "inf"
        print(
            f"{size} | {mean_s:.4f} | {mean_p:.4f} | {s_str}",
            flush=True,
        )
    print()


def section2_scaling_cores() -> None:
    n = 500
    cores = [1, 2, 4, 8, 16, 20]
    baseline: float | None = None

    print("Масштабованість від кількості процесів (N=500)")
    print(f"10 прогонів на кожне значення процесів")
    print(
        "Кількість процесів | Паралельний час (с) | Прискорення",
        flush=True,
    )
    print("-" * 58, flush=True)

    for core in cores:
        times: list[float] = []
        for _ in range(ITERATIONS):
            seed = random.randrange(2**31)
            lessons, caps = build_problem(n, seed)
            g_p = ParallelGeneticAlgorithm(
                POP_SIZE,
                MAX_GEN,
                MUTATION_RATE,
                CROSSOVER_RATE,
                ROOMS,
                TIMESLOTS,
                caps,
                rng=random.Random(seed),
            )
            t0 = time.perf_counter()
            g_p.run(lessons, workers_count=core)
            t1 = time.perf_counter()
            times.append(t1 - t0)

        mean_t = sum(times) / len(times)
        if core == 1:
            baseline = mean_t
        assert baseline is not None
        sp = baseline / mean_t if mean_t > 0 else float("inf")
        sp_str = f"{sp:.4f}" if sp != float("inf") else "inf"
        print(
            f"{core} | {mean_t:.4f} | {sp_str}",
            flush=True,
        )
    print()


def main() -> None:
    warmup_three_runs_n50()
    section1_speed_vs_size()
    section2_scaling_cores()


if __name__ == "__main__":
    main()
