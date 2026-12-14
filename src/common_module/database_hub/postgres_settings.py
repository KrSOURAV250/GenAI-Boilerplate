"""
Lazy Postgres connection + pool settings for normal application use.

Self-contained: classmethods load values from .env once, then reuse the cache.
Call reset() after changing env vars.

Subclasses should set ``_prefix`` and redeclare every ``_*`` cache attribute so
app and specialized DBs (e.g. vector) do not share cached values via the MRO.

Env (prefix APP_POSTGRES by default):
  {PREFIX}_USER, {PREFIX}_PASSWORD, {PREFIX}_HOST, {PREFIX}_PORT, {PREFIX}_DB,
  {PREFIX}_POOL_SIZE, {PREFIX}_MAX_OVERFLOW, {PREFIX}_POOL_TIMEOUT
"""

from decouple import config


class PostgresSettings:
    """Factory/registry for Postgres connection and pool settings."""

    _prefix: str = "APP_POSTGRES"

    _user: str | None = None
    _password: str | None = None
    _host: str | None = None
    _port: str | None = None
    _db: str | None = None
    _pool_size: int | None = None
    _max_overflow: int | None = None
    _pool_timeout: int | None = None
    _connection_string: str | None = None

    @classmethod
    def connection_string(cls, driver: str = "asyncpg") -> str:
        """Return shared SQLAlchemy URL (built once, then reused)."""
        if cls._connection_string is None:
            cls._connection_string = (
                f"postgresql+{driver}://{cls.user()}:{cls.password()}"
                f"@{cls.host()}:{cls.port()}/{cls.db()}"
            )
        return cls._connection_string

    @classmethod
    def user(cls) -> str:
        """Return {PREFIX}_USER from .env."""
        if cls._user is None:
            cls._user = config(f"{cls._prefix}_USER")
        return cls._user

    @classmethod
    def password(cls) -> str:
        """Return {PREFIX}_PASSWORD from .env."""
        if cls._password is None:
            cls._password = config(f"{cls._prefix}_PASSWORD")
        return cls._password

    @classmethod
    def host(cls) -> str:
        """Return {PREFIX}_HOST (default: localhost)."""
        if cls._host is None:
            cls._host = config(f"{cls._prefix}_HOST", default="localhost")
        return cls._host

    @classmethod
    def port(cls) -> str:
        """Return {PREFIX}_PORT (default: 6024)."""
        if cls._port is None:
            cls._port = config(f"{cls._prefix}_PORT", default="6024")
        return cls._port

    @classmethod
    def db(cls) -> str:
        """Return {PREFIX}_DB from .env."""
        if cls._db is None:
            cls._db = config(f"{cls._prefix}_DB")
        return cls._db

    @classmethod
    def pool_size(cls) -> int:
        """Return persistent pool size (default: 5)."""
        if cls._pool_size is None:
            cls._pool_size = config(f"{cls._prefix}_POOL_SIZE", default=5, cast=int)
        return cls._pool_size

    @classmethod
    def max_overflow(cls) -> int:
        """Return overflow connections beyond pool_size (default: 10)."""
        if cls._max_overflow is None:
            cls._max_overflow = config(
                f"{cls._prefix}_MAX_OVERFLOW", default=10, cast=int
            )
        return cls._max_overflow

    @classmethod
    def pool_timeout(cls) -> int:
        """Return seconds a waiter blocks for a free connection (default: 30)."""
        if cls._pool_timeout is None:
            cls._pool_timeout = config(
                f"{cls._prefix}_POOL_TIMEOUT", default=30, cast=int
            )
        return cls._pool_timeout

    @classmethod
    def reset(cls) -> None:
        """Clear the cache so the next accessors reload from .env."""
        cls._user = None
        cls._password = None
        cls._host = None
        cls._port = None
        cls._db = None
        cls._pool_size = None
        cls._max_overflow = None
        cls._pool_timeout = None
        cls._connection_string = None
