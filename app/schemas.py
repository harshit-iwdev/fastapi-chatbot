from pydantic import BaseModel
from typing import List

class ChatRequest(BaseModel):
    user_id: str
    message: str

class ChatResponse(BaseModel):
    response: str

class KnowledgeBaseRequest(BaseModel):
    content: str

class KnowledgeBaseResponse(BaseModel):
    id: int
    content: str
    embedding: List[float]
