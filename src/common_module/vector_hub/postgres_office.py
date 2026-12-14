"""
Lazy Postgres / pgvector settings for GenAI pipelines.

Extends app ``PostgresSettings`` with vector-store knobs. Connection/pool env
uses the ``POSTGRES_*`` prefix (same as docker-compose / pgvector). Call reset()
after changing env vars.

Env: POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB,
     SCHEMA_NAME, TABLE_NAME, VECTOR_SIZE,
     POSTGRES_POOL_SIZE, POSTGRES_MAX_OVERFLOW, POSTGRES_POOL_TIMEOUT,
     HNSW_INDEX_NAME
"""

from decouple import config

from common_module.database_hub.postgres_settings import PostgresSettings


class VectorPostgresSettings(PostgresSettings):
    """Postgres connection/pool plus HNSW / vector-store table settings."""

    _prefix: str = "POSTGRES"

    # Redeclare caches so vector and app settings never share values via MRO.
    _user: str | None = None
    _password: str | None = None
    _host: str | None = None
    _port: str | None = None
    _db: str | None = None
    _pool_size: int | None = None
    _max_overflow: int | None = None
    _pool_timeout: int | None = None
    _connection_string: str | None = None

    _schema_name: str | None = None
    _table_name: str | None = None
    _vector_size: int | None = None
    _hnsw_index_name: str | None = None

    @classmethod
    def schema_name(cls) -> str:
        """Return SCHEMA_NAME (default: public). Must exist before table init."""
        if cls._schema_name is None:
            cls._schema_name = config("SCHEMA_NAME", default="public")
        return cls._schema_name

    @classmethod
    def table_name(cls) -> str:
        """Return TABLE_NAME for the vector store (default: vectorstore)."""
        if cls._table_name is None:
            cls._table_name = config("TABLE_NAME", default="vectorstore")
        return cls._table_name

    @classmethod
    def vector_size(cls) -> int:
        """Return VECTOR_SIZE; must match the embedding model dimension."""
        if cls._vector_size is None:
            cls._vector_size = config("VECTOR_SIZE", default=1024, cast=int)
        return cls._vector_size

    @classmethod
    def hnsw_index_name(cls) -> str:
        """Return HNSW_INDEX_NAME used by apply_hnsw / reindex / drop_index."""
        if cls._hnsw_index_name is None:
            cls._hnsw_index_name = config("HNSW_INDEX_NAME", default="my-hnsw-index")
        return cls._hnsw_index_name

    @classmethod
    def reset(cls) -> None:
        """Clear connection/pool and vector-specific caches."""
        super().reset()
        cls._schema_name = None
        cls._table_name = None
        cls._vector_size = None
        cls._hnsw_index_name = None


# Backward-compatible alias for existing imports.
PostgresSettings = VectorPostgresSettings
