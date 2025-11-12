from fastapi import FastAPI
from app.routes import chatbot
from app.models import Base
from app.db import engine, init_db
from app.routes.training import router as training_router
from app.routes import chat, train
from app.routes.knowledge import router as knowledge_router

app = FastAPI(title="Wise Mind Chatbot API")

@app.on_event("startup")
async def on_startup():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await init_db()

app.include_router(chatbot.router, prefix="/api/v1", tags=["Chatbot"])
app.include_router(training_router, prefix="/api/v1", tags=["Fine-tuning"])
app.include_router(chat.router, prefix="/api/v1", tags=["Chat"])
app.include_router(train.router, prefix="/api/v1", tags=["Train"])
app.include_router(knowledge_router, prefix="/api/v1", tags=["Knowledge"])
