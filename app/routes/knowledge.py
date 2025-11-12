from fastapi import APIRouter, HTTPException
from app.services.rag import rag_ingest_text

router = APIRouter()

@router.post("/knowledge")
async def add_knowledge(payload: dict):
    """
    Ingest content into Pinecone via LangChain vectorstore.
    Payload: { "content": "text to store" }
    """
    try:
        content = payload.get("content")
        if not content or not content.strip():
            raise HTTPException(status_code=400, detail="Content required")

        chunks_added = rag_ingest_text(content)
        return {"message": "Content stored successfully", "chunks": chunks_added}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


