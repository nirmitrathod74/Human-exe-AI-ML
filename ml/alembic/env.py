"""Alembic environment reading HUMAN_EXE_DATABASE_URL from environment (never hardcoded)."""

from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import engine_from_config, pool

from src.db.models import Base
from src.utils.config import ML_ROOT

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_url() -> str:
    env_path = ML_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    url = (
        os.environ.get("HUMAN_EXE_MIGRATION_DATABASE_URL", "").strip()
        or os.environ.get("HUMAN_EXE_DATABASE_URL", "").strip()
    )
    if not url:
        raise RuntimeError(
            "HUMAN_EXE_MIGRATION_DATABASE_URL or HUMAN_EXE_DATABASE_URL must be set to run Alembic migrations."
        )
    return url


def run_migrations_offline() -> None:
    context.configure(url=_get_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    cfg = config.get_section(config.config_ini_section, {})
    cfg["sqlalchemy.url"] = _get_url()
    connectable = engine_from_config(cfg, prefix="sqlalchemy.", poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
