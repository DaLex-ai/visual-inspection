import os
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RECIPES = ("bottle", "screw_bag")
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_BATCH = 8
MAX_PIXELS = 12_000_000


@dataclass(frozen=True)
class Settings:
    database: Path
    capacity: int = 16
    lease_seconds: float = 30
    max_attempts: int = 3
    dsn: str | None = None

    def __post_init__(self):
        if self.capacity < 1 or self.lease_seconds <= 0 or self.max_attempts < 1:
            raise ValueError("Capacity, lease duration and maximum attempts must be positive.")

    @classmethod
    def from_environment(cls):
        return cls(
            Path(os.getenv("INSPECTION_DB", "runtime/inspection.sqlite3")),
            int(os.getenv("INSPECTION_QUEUE_CAPACITY", "16")),
            float(os.getenv("INSPECTION_LEASE_SECONDS", "30")),
            int(os.getenv("INSPECTION_MAX_ATTEMPTS", "3")),
            os.getenv("INSPECTION_DATABASE_URL"),
        )
