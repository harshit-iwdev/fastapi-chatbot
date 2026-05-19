from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy import text
from app.config import settings

engine = create_async_engine(settings.DATABASE_URL, echo=True)
async_session = sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

async def get_db():
    async with async_session() as session:
        yield session


# Create table for knowledge storage
async def init_db():
    async with engine.begin() as conn:
        # Create extension first
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        print("Vector extension created")
        # Create table
        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS knowledge_base (
                id SERIAL PRIMARY KEY,
                content TEXT,
                embedding vector(1536)  -- Titan Embeddings = 1536 dims
            );
        """))