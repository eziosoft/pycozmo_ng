"""Result of scoring one candidate patch against the template bank."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MarkerMatch:
    """Best template match for a patch, plus what it beat.

    :param marker_id: Index into the detector's ``target_markers``.
    :param rotation: Quarter-turns of the winning template (0-3).
    :param score: Correlation with the winning template (-1..1).
    :param runner_up: Best score belonging to a *different* object (a
        different cube). Ambiguous matches — a patch that fits two cubes
        equally well — leave the two within noise of each other.
    :param alignment: Template crop fraction the winner came from.
    """

    marker_id: int
    rotation: int
    score: float
    runner_up: float
    alignment: float

    @property
    def margin(self) -> float:
        """How far the winner is ahead of the best other object."""
        return self.score - self.runner_up
