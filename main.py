from __future__ import annotations

import random
import time
from typing import Type

from algorithm import GeneticAlgorithm
from models import Lesson
from parallel_algorithm import ParallelGeneticAlgorithm


def generate_mock_lessons(
    *,
    n_lessons: int,
    n_courses: int,
    n_groups: int,
    n_teachers: int,
    rng: random.Random,
) -> list[Lesson]:
    lessons: list[Lesson] = []
    for _ in range(n_lessons):
        lessons.append(
            Lesson(
                course_id=rng.randrange(n_courses),
                group_id=rng.randrange(n_groups),
                teacher_id=rng.randrange(n_teachers),
                student_count=rng.randint(15, 100),
            )
        )
    return lessons


def run_benchmark_block(
    title: str,
    ga_cls: Type[GeneticAlgorithm],
    rooms: list[int],
    timeslots: list[int],
    room_capacities: dict[int, int],
    lessons_by_size: dict[int, list[Lesson]],
    test_sizes: list[int],
) -> None:
    print(title)
    print()
    rng = random.Random(20)
    print("Виконується розігрівочний прогін...")
    warmup_lessons = generate_mock_lessons(
        n_lessons=20,
        n_courses=7,
        n_groups=4,
        n_teachers=6,
        rng=rng,
    )
    warmup_ga = ga_cls(
        pop_size=10,
        max_gen=10,
        mutation_rate=0.2,
        crossover_rate=0.8,
        rooms=rooms,
        timeslots=timeslots,
        room_capacities=room_capacities,
        rng=rng,
    )
    warmup_ga.run(warmup_lessons)
    print("Розігрів завершено. Починаємо основні тести.\n")

    col1 = "Кількість занять"
    col2 = "Час виконання (с)"
    col3 = "Кращий фітнес"
    w1, w2, w3 = 20, 22, 18
    print(f"{col1:<{w1}} {col2:<{w2}} {col3:<{w3}}")
    print(f"{'-' * w1} {'-' * w2} {'-' * w3}")

    for size in test_sizes:
        base_lessons = lessons_by_size[size]
        ga_rng = random.Random(1000 + size)
        ga = ga_cls(
            pop_size=50,
            max_gen=500,
            mutation_rate=0.2,
            crossover_rate=0.8,
            rooms=rooms,
            timeslots=timeslots,
            room_capacities=room_capacities,
            rng=ga_rng,
        )
        t0 = time.perf_counter()
        best = ga.run(base_lessons)
        t1 = time.perf_counter()
        elapsed_s = t1 - t0
        print(f"{size:<{w1}d} {elapsed_s:<{w2}.6f} {best.fitness:<{w3}.6f}")
    print()


def main() -> None:
    rooms = list(range(10))
    timeslots = list(range(40))
    setup_rng = random.Random(20)
    room_capacities = {room_id: setup_rng.randint(30, 120) for room_id in rooms}

    test_sizes = [50, 100, 200, 300, 400, 500, 1000, 2000]
    data_rng = random.Random(20)
    lessons_by_size: dict[int, list[Lesson]] = {}
    for size in test_sizes:
        n_courses = max(3, size // 3)
        n_groups = max(2, size // 10 + 2)
        n_teachers = max(3, size // 8 + 3)
        lessons_by_size[size] = generate_mock_lessons(
            n_lessons=size,
            n_courses=n_courses,
            n_groups=n_groups,
            n_teachers=n_teachers,
            rng=data_rng,
        )

    run_benchmark_block(
        "----- Послідовний варіант (GeneticAlgorithm) -----",
        GeneticAlgorithm,
        rooms,
        timeslots,
        room_capacities,
        lessons_by_size,
        test_sizes,
    )
    run_benchmark_block(
        "----- Паралельний варіант (ParallelGeneticAlgorithm) -----",
        ParallelGeneticAlgorithm,
        rooms,
        timeslots,
        room_capacities,
        lessons_by_size,
        test_sizes,
    )


if __name__ == "__main__":
    main()
