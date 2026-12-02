"""Database connection and session management."""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.config import settings
from src.models.database import Base, RouteFeedback, RouteHistory, RouteRecommendation

logger = logging.getLogger(__name__)

# Create async engine
engine = create_async_engine(
    settings.database_url,
    echo=settings.database_echo,
    future=True,
)

# Create async session factory
async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def init_db() -> None:
    """Initialize the database by creating all tables.

    This should be called on application startup.
    Creates the data directory if it doesn't exist and initializes all tables.
    """
    # Ensure the data directory exists
    if "sqlite" in settings.database_url:
        db_path = settings.database_url.split("///")[-1]
        data_dir = Path(db_path).parent
        data_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured data directory exists: {data_dir}")

    # Create all tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        logger.info("Database tables created successfully")


async def close_db() -> None:
    """Close database connections.

    This should be called on application shutdown.
    """
    await engine.dispose()
    logger.info("Database connections closed")


@asynccontextmanager
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Get a database session.

    This is an async context manager that yields a database session
    and automatically handles commit/rollback and cleanup.

    Usage:
        async with get_db_session() as session:
            # Use session here
            result = await session.execute(select(RouteHistory))
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency for FastAPI endpoints to get database session.

    Usage in FastAPI:
        @app.get("/routes")
        async def get_routes(db: AsyncSession = Depends(get_db)):
            result = await db.execute(select(RouteHistory))
            return result.scalars().all()
    """
    async with get_db_session() as session:
        yield session


async def save_route_recommendation(data: dict) -> RouteRecommendation:
    async with get_db_session() as session:
        rec = RouteRecommendation(**data)
        session.add(rec)
        await session.flush()
        return rec


async def get_route_recommendation(rec_id: str) -> RouteRecommendation | None:
    async with get_db_session() as session:
        result = await session.execute(
            select(RouteRecommendation).where(RouteRecommendation.id == rec_id)
        )
        return result.scalar_one_or_none()


async def save_route_history(data: dict) -> RouteHistory:
    async with get_db_session() as session:
        entry = RouteHistory(**data)
        session.add(entry)
        await session.flush()
        return entry


async def get_recent_route_history(limit: int = 10) -> list[RouteHistory]:
    async with get_db_session() as session:
        result = await session.execute(
            select(RouteHistory).order_by(desc(RouteHistory.date)).limit(limit)
        )
        return list(result.scalars().all())


async def save_route_feedback(data: dict) -> RouteFeedback:
    async with get_db_session() as session:
        fb = RouteFeedback(**data)
        session.add(fb)
        await session.flush()
        return fb


async def get_pending_recommendations(limit: int = 10) -> list[RouteRecommendation]:
    """Recommendations where user hasn't responded (was_followed is NULL)."""
    async with get_db_session() as session:
        result = await session.execute(
            select(RouteRecommendation)
            .where(RouteRecommendation.was_followed == None)  # noqa: E711
            .where(RouteRecommendation.notification_sent_at != None)  # noqa: E711
            .order_by(desc(RouteRecommendation.created_at))
            .limit(limit)
        )
        return list(result.scalars().all())


async def get_recommendation_history(limit: int = 10) -> list[RouteRecommendation]:
    async with get_db_session() as session:
        result = await session.execute(
            select(RouteRecommendation).order_by(desc(RouteRecommendation.created_at)).limit(limit)
        )
        return list(result.scalars().all())
