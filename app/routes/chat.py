from fastapi import APIRouter, HTTPException
from sqlalchemy import text
from app.db import engine
from app.services.bedrock_client import get_embedding, ask_bedrock

router = APIRouter()

@router.post("/chat")
async def chat_with_bot(payload: dict):
    try:
        user_message = payload.get("message")
        if not user_message:
            raise HTTPException(status_code=400, detail="Message required")

        user_vector = get_embedding(user_message)

        # Find top 3 similar knowledge entries
        query = text("""
            SELECT content, embedding <=> :uvec AS distance
            FROM knowledge_base
            ORDER BY embedding <=> :uvec
            LIMIT 3;
        """)
        with engine.connect() as conn:
            results = conn.execute(query, {"uvec": user_vector}).fetchall()

        context = "\n".join([row[0] for row in results])
        full_prompt = f"Use the context below to answer in 3 sentences max.\n\nContext:\n{context}\n\nQuestion: {user_message}"

        answer = ask_bedrock(full_prompt)
        return {"response": answer}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
