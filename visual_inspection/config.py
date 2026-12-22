"""Runtime configuration, shared by API and workers."""

from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT = Path(__file__).resolve().parents[1]
RECIPES = ("bottle", "screw_bag")
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_BATCH = 8
MAX_PIXELS = 12_000_000


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="INSPECTION_",
        frozen=True,
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    database: Path = Field(Path("runtime/inspection.sqlite3"), validation_alias="INSPECTION_DB")
    capacity: Annotated[int, Field(gt=0)] = Field(16, validation_alias="INSPECTION_QUEUE_CAPACITY")
    lease_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 30
    max_attempts: Annotated[int, Field(gt=0)] = 3
    dsn: str | None = Field(None, validation_alias="INSPECTION_DATABASE_URL", repr=False)
    environment: Literal["local", "production"] = "local"
    users: SecretStr = SecretStr("{}")
    operators: str = ""
    products_file: Path | None = None
    requests_per_minute: Annotated[int, Field(ge=0)] = 300
    upload_timeout: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 15
    upload_slots: Annotated[int, Field(gt=0)] = 4

    def __init__(self, database=None, **values):
        # Preserve the original positional Path constructor and field-name kwargs.
        if database is not None:
            values["database"] = database
        super().__init__(**values)

    @property
    def credentials(self):
        import json

        return json.loads(self.users.get_secret_value() or "{}")

    @model_validator(mode="after")
    def validate_security(self):
        users = self.credentials
        if not isinstance(users, dict) or any(
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", name)
            or name == "__local__"
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            for name, digest in users.items()
        ):
            raise ValueError("INSPECTION_USERS must map usernames to SHA-256 token digests.")
        operators = set(filter(None, self.operators.split(",")))
        if not operators <= users.keys():
            raise ValueError("Unknown operator account.")
        if self.environment == "production" and (not users or not self.requests_per_minute):
            raise ValueError("Production requires credentials and rate limiting.")
        if self.environment == "production" and self.dsn:
            from sqlalchemy.engine import make_url

            password = make_url(self.dsn).password
            if not password or len(password) < 20:
                raise ValueError("Production requires a strong database password.")
        return self

    @classmethod
    def from_environment(cls):
        return cls()
