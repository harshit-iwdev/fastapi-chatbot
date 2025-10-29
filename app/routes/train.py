# from fastapi import APIRouter, HTTPException
# from sqlalchemy import text
# from app.db import engine
# from app.services.bedrock_client import get_embedding

# router = APIRouter()

# @router.post("/train")
# async def train_knowledge(payload: dict):
#     try:
#         content = payload.get("content")
#         if not content:
#             raise HTTPException(status_code=400, detail="Content required")

#         embedding = get_embedding(content)

#         with engine.connect() as conn:
#             conn.execute(
#                 text("INSERT INTO knowledge_base (content, embedding) VALUES (:c, :e)"),
#                 {"c": content, "e": embedding}
#             )

#         return {"message": "Content stored successfully"}

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))



from fastapi import APIRouter, UploadFile, HTTPException
from app.utils.dataset_builder import build_fine_tune_jsonl
from app.config import settings
import openai
import json
import tempfile
import os

router = APIRouter()
openai.api_key = settings.OPENAI_API_KEY


@router.get("/train")
async def get_train():
    return {"message": "Hello, World!"}


@router.post("/train")
async def train_model(file: UploadFile):
    """
    Upload a JSON file with conversation examples and fine-tune a model.
    """
    try:
        print(file, "---file---47")
        data = json.load(file.file)
        print(data, "---data---48")
        if not isinstance(data, list):
            raise ValueError("File must contain a list of {user, assistant} pairs")

        # Step 1: Build JSONL file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl") as tmp:
            dataset_path = build_fine_tune_jsonl(data, tmp.name)
        print(dataset_path, "---dataset_path---55")
        # Step 2: Upload training file to OpenAI
        with open(dataset_path, "rb") as f:
            upload = openai.File.create(file=f, purpose="fine-tune")
        print(upload, "---upload---59")
        # Step 3: Create fine-tune job
        job = openai.FineTune.create(
            training_file=upload.id,
            model="openai.gpt-oss-20b-1:0"
            # model="openai.gpt-oss-20b-1:0" || "gpt-4o-mini"
        )
        print(job, "---job---65")
        return {"status": "training_started", "job_id": job.id, "training_file": upload.id}

    except Exception as e:
        print(f"Error training model: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))