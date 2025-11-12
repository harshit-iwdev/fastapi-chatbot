from fastapi import APIRouter, HTTPException
from app.services.rag import rag_chat

router = APIRouter()

@router.post("/chat")
async def chat_with_bot(payload: dict):
    try:
        user_message = payload.get("message")
        if not user_message:
            raise HTTPException(status_code=400, detail="Message required")

        answer = rag_chat(user_message)
        return {"response": answer}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
