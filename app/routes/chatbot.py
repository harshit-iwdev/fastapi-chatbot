from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from app.db import get_db
from app.models import ChatSession
from app.schemas import ChatRequest, ChatResponse
from app.services.chatbot_service import generate_bot_response

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest, db: AsyncSession = Depends(get_db)):
    response_text = await generate_bot_response(payload.message)

    new_chat = ChatSession(user_id=payload.user_id, message=payload.message, response=response_text)
    db.add(new_chat)
    await db.commit()
    await db.refresh(new_chat)

    return ChatResponse(response=response_text)
