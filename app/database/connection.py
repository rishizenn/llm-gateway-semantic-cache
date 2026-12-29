"""Opens the database and creates the tables."""
import logging

from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import StaticPool

from .models import Base, CachedResponse


log = logging.getLogger("uvicorn.error")


def database(url: str):
    options = {"pool_pre_ping": True}
    if url in {"sqlite://", "sqlite:///:memory:"}:
        options["connect_args"] = {"check_same_thread": False}
        options["poolclass"] = StaticPool
    engine = create_engine(url, **options)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", speed_up_sqlite)
    return engine


def speed_up_sqlite(connection, _):
    """Write-ahead logging: the log row written for every request no longer blocks other requests.

    The trade-off is that a power cut can lose the last few rows. It can't damage the file.
    """
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")


def ping(engine):
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def prepare(engine) -> bool:
    """Create missing tables. Returns whether this database can store embeddings."""
    vectors = True
    if engine.dialect.name == "postgresql":
        try:
            with engine.begin() as connection:
                connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        except SQLAlchemyError:
            ping(engine)  # A database that is down should still stop startup.
            log.warning("This PostgreSQL has no pgvector extension, so semantic caching is off.")
            vectors = False
    tables = [table for table in Base.metadata.sorted_tables if vectors or table is not CachedResponse.__table__]
    Base.metadata.create_all(engine, tables=tables)
    return vectors
