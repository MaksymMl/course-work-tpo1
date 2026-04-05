from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Mapping, Sequence, Tuple

from models import Lesson, Schedule


def compute_schedule_fitness(
    schedule: Schedule,
    room_capacities: Mapping[int, int],
    timeslots: Sequence[int],
    slots_per_day: int,
    max_lessons_per_day: int,
) -> float:
    lessons = schedule.lessons
    hard_conflicts = 0
    soft_penalties = 0

    cap = dict(room_capacities)
    spd = slots_per_day

    group_daily_slots: Dict[int, Dict[int, List[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    teacher_daily_slots: Dict[int, Dict[int, List[int]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for lesson in lessons:
        if cap[lesson.room_id] < lesson.student_count:
            hard_conflicts += 1

        day = lesson.timeslot_id // spd
        slot_in_day = lesson.timeslot_id % spd
        group_daily_slots[lesson.group_id][day].append(slot_in_day)
        teacher_daily_slots[lesson.teacher_id][day].append(slot_in_day)

    for _gid, by_day in group_daily_slots.items():
        for _day, slots in by_day.items():
            if len(slots) > 1:
                uniq_slots = sorted(set(slots))
                if len(uniq_slots) > 1:
                    soft_penalties += (
                        (max(uniq_slots) - min(uniq_slots) + 1) - len(uniq_slots)
                    )
            if len(slots) > max_lessons_per_day:
                hard_conflicts += len(slots) - max_lessons_per_day

    num_days = max(1, len(timeslots) // spd)
    for _gid, by_day in group_daily_slots.items():
        counts_per_day = [len(by_day.get(d, [])) for d in range(num_days)]
        diff = max(counts_per_day) - min(counts_per_day)
        if diff > 2:
            soft_penalties += diff - 2

    for _tid, by_day in teacher_daily_slots.items():
        for _day, slots in by_day.items():
            if len(slots) > 1:
                uniq_slots = sorted(set(slots))
                if len(uniq_slots) > 1:
                    soft_penalties += (
                        (max(uniq_slots) - min(uniq_slots) + 1) - len(uniq_slots)
                    )

    n = len(lessons)
    for i in range(n):
        a = lessons[i]
        for j in range(i + 1, n):
            b = lessons[j]
            if a.timeslot_id != b.timeslot_id:
                continue
            if a.teacher_id == b.teacher_id:
                hard_conflicts += 1
            if a.group_id == b.group_id:
                hard_conflicts += 1
            if a.room_id == b.room_id:
                hard_conflicts += 1

    total_score = (hard_conflicts * 100) + soft_penalties
    fitness = 1.0 / (1.0 + total_score)
    schedule.fitness = fitness
    return fitness


class GeneticAlgorithm:
    def __init__(
        self,
        pop_size: int,
        max_gen: int,
        mutation_rate: float,
        crossover_rate: float,
        rooms: Sequence[int],
        timeslots: Sequence[int],
        room_capacities: Mapping[int, int],
        *,
        slots_per_day: int = 8,
        max_lessons_per_day: int = 7,
        tournament_k: int = 3,
        rng: random.Random | None = None,
    ) -> None:
        if pop_size < 2:
            raise ValueError("pop_size must be >= 2")
        if max_gen < 1:
            raise ValueError("max_gen must be >= 1")
        if not (0.0 <= mutation_rate <= 1.0):
            raise ValueError("mutation_rate must be in [0.0, 1.0]")
        if not (0.0 <= crossover_rate <= 1.0):
            raise ValueError("crossover_rate must be in [0.0, 1.0]")
        if len(rooms) == 0:
            raise ValueError("rooms must be non-empty")
        if len(timeslots) == 0:
            raise ValueError("timeslots must be non-empty")
        if tournament_k < 2:
            raise ValueError("tournament_k must be >= 2")
        if slots_per_day < 1:
            raise ValueError("slots_per_day must be >= 1")
        if max_lessons_per_day < 0:
            raise ValueError("max_lessons_per_day must be >= 0")

        self.room_capacities: Dict[int, int] = dict(room_capacities)
        for room_id in rooms:
            if room_id not in self.room_capacities:
                raise ValueError(
                    f"room_capacities missing entry for room_id={room_id}"
                )

        self.pop_size = pop_size
        self.max_gen = max_gen
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.rooms = list(rooms)
        self.timeslots = list(timeslots)
        self.slots_per_day = slots_per_day
        self.max_lessons_per_day = max_lessons_per_day
        self.tournament_k = tournament_k
        self.rng = rng or random.Random()

    def calculate_fitness(self, schedule: Schedule) -> float:
        return compute_schedule_fitness(
            schedule,
            self.room_capacities,
            self.timeslots,
            self.slots_per_day,
            self.max_lessons_per_day,
        )

    def initialize_population(self, base_lessons: Sequence[Lesson]) -> List[Schedule]:
        population: List[Schedule] = []
        for _ in range(self.pop_size):
            lessons_copy: List[Lesson] = []
            for lesson in base_lessons:
                lessons_copy.append(
                    replace(
                        lesson,
                        room_id=self.rng.choice(self.rooms),
                        timeslot_id=self.rng.choice(self.timeslots),
                    )
                )
            population.append(Schedule(lessons=lessons_copy))
        return population

    def tournament_selection(self, population: Sequence[Schedule]) -> Schedule:
        k = min(self.tournament_k, len(population))
        contestants = self.rng.sample(list(population), k=k)
        return max(contestants, key=lambda s: s.fitness)

    def crossover(self, parent1: Schedule, parent2: Schedule) -> Tuple[Schedule, Schedule]:
        n = len(parent1.lessons)
        if n != len(parent2.lessons):
            raise ValueError("Parents must have the same number of lessons")
        if n == 0:
            return Schedule([]), Schedule([])
        if n == 1:
            return self._clone_schedule(parent1), self._clone_schedule(parent2)

        cut = self.rng.randint(1, n - 1)

        child1_lessons: List[Lesson] = []
        child2_lessons: List[Lesson] = []
        for i in range(n):
            if i < cut:
                child1_lessons.append(replace(parent1.lessons[i]))
                child2_lessons.append(replace(parent2.lessons[i]))
            else:
                child1_lessons.append(replace(parent2.lessons[i]))
                child2_lessons.append(replace(parent1.lessons[i]))

        return Schedule(child1_lessons), Schedule(child2_lessons)

    def mutate(self, schedule: Schedule) -> None:
        if not schedule.lessons:
            return
        if self.rng.random() > self.mutation_rate:
            return

        lesson_idx = self.rng.randrange(len(schedule.lessons))
        lesson = schedule.lessons[lesson_idx]

        if self.rng.random() < 0.5:
            schedule.lessons[lesson_idx] = replace(lesson, room_id=self.rng.choice(self.rooms))
        else:
            schedule.lessons[lesson_idx] = replace(
                lesson, timeslot_id=self.rng.choice(self.timeslots)
            )

    def run(self, base_lessons: Sequence[Lesson]) -> Schedule:
        population = self.initialize_population(base_lessons)
        for s in population:
            self.calculate_fitness(s)

        best = max(population, key=lambda s: s.fitness)
        best = self._clone_schedule(best)
        best.fitness = best.fitness

        for _gen in range(self.max_gen):
            new_population: List[Schedule] = []

            while len(new_population) < self.pop_size:
                p1 = self.tournament_selection(population)
                p2 = self.tournament_selection(population)

                if self.rng.random() < self.crossover_rate:
                    c1, c2 = self.crossover(p1, p2)
                else:
                    c1, c2 = self._clone_schedule(p1), self._clone_schedule(p2)

                self.mutate(c1)
                self.mutate(c2)

                self.calculate_fitness(c1)
                new_population.append(c1)
                if len(new_population) < self.pop_size:
                    self.calculate_fitness(c2)
                    new_population.append(c2)

            population = new_population
            gen_best = max(population, key=lambda s: s.fitness)
            if gen_best.fitness > best.fitness:
                best = self._clone_schedule(gen_best)
                best.fitness = gen_best.fitness

        return best

    def _clone_schedule(self, schedule: Schedule) -> Schedule:
        lessons_copy = [replace(lesson) for lesson in schedule.lessons]
        return Schedule(lessons=lessons_copy, fitness=schedule.fitness)
