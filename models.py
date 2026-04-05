from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(slots=True)
class Lesson:
    course_id: int
    group_id: int
    teacher_id: int
    student_count: int
    room_id: int = -1
    timeslot_id: int = -1


@dataclass
class Schedule:
    lessons: List[Lesson] = field(default_factory=list)
    fitness: float = 0.0
