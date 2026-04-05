from __future__ import annotations

import os
from multiprocessing import Pool
from typing import List, Sequence

from algorithm import GeneticAlgorithm, compute_schedule_fitness
from models import Lesson, Schedule


def _pool_fitness_task(payload: tuple) -> float:
    schedule, room_capacities, timeslots, slots_per_day, max_lessons_per_day = payload
    return compute_schedule_fitness(
        schedule,
        room_capacities,
        timeslots,
        slots_per_day,
        max_lessons_per_day,
    )


class ParallelGeneticAlgorithm(GeneticAlgorithm):
    def _evaluate_population_parallel(self, pool: Pool, population: List[Schedule]) -> None:
        payloads = [
            (
                s,
                self.room_capacities,
                self.timeslots,
                self.slots_per_day,
                self.max_lessons_per_day,
            )
            for s in population
        ]
        fitnesses = pool.map(_pool_fitness_task, payloads)
        for sched, fit in zip(population, fitnesses):
            sched.fitness = fit

    def run(
        self,
        base_lessons: Sequence[Lesson],
        *,
        workers_count: int | None = None,
    ) -> Schedule:
        if workers_count is not None and workers_count < 1:
            raise ValueError("workers_count must be >= 1")
        n_workers = (
            workers_count if workers_count is not None else (os.cpu_count() or 1)
        )
        population = self.initialize_population(base_lessons)

        with Pool(processes=n_workers) as pool:
            self._evaluate_population_parallel(pool, population)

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

                    new_population.append(c1)
                    if len(new_population) < self.pop_size:
                        new_population.append(c2)

                self._evaluate_population_parallel(pool, new_population)
                population = new_population
                gen_best = max(population, key=lambda s: s.fitness)
                if gen_best.fitness > best.fitness:
                    best = self._clone_schedule(gen_best)
                    best.fitness = gen_best.fitness

        return best
