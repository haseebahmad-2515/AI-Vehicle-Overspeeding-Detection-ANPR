"""
Overspeeding Violation Rule Engine.

Confirms overspeeding only when a tracked vehicle maintains a valid, smoothed
speed above the configured speed limit for N consecutive frames inside the
calibrated road measurement zone. Prevents duplicate records per track ID.
"""


class ViolationDetector:
    """Stateful overspeeding violation detector with frame-persistence filtering."""

    def __init__(self, speed_limit: float, required_frames: int = 5) -> None:
        self.speed_limit = float(speed_limit)
        self.required_frames = max(1, int(required_frames))

        self.over_speed_counts: dict[int, int] = {}
        self.recorded_vehicles: set[int] = set()

    def check_violation(
        self,
        track_id: int,
        speed: float,
        valid: bool = True,
    ) -> bool:
        """
        Return True exactly once when track_id is newly confirmed overspeeding.
        """
        if track_id in self.recorded_vehicles:
            return False

        if not valid:
            return False

        if speed > self.speed_limit:
            self.over_speed_counts[track_id] = self.over_speed_counts.get(track_id, 0) + 1
        else:
            # Decay gently instead of instant reset so brief 1-frame dips don't erase persistence
            current = self.over_speed_counts.get(track_id, 0)
            self.over_speed_counts[track_id] = max(0, current - 1)

        if self.over_speed_counts.get(track_id, 0) >= self.required_frames:
            self.recorded_vehicles.add(track_id)
            return True

        return False

    def is_violator(self, track_id: int) -> bool:
        """Return True if track_id has already been flagged as overspeeding."""
        return track_id in self.recorded_vehicles
