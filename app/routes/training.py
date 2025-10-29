from fastapi import APIRouter, UploadFile, HTTPException
from app.utils.dataset_builder import build_fine_tune_jsonl
from app.config import settings
import openai
import json
import tempfile
import os

router = APIRouter()
openai.api_key = settings.OPENAI_API_KEY

@router.post("/train")
async def train_model(file: UploadFile):
    """
    Upload a JSON file with conversation examples and fine-tune a model.
    """
    try:
        data = json.load(file.file)
        if not isinstance(data, list):
            raise ValueError("File must contain a list of {user, assistant} pairs")

        # Step 1: Build JSONL file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl") as tmp:
            dataset_path = build_fine_tune_jsonl(data, tmp.name)

        # Step 2: Upload training file to OpenAI
        with open(dataset_path, "rb") as f:
            upload = openai.File.create(file=f, purpose="fine-tune")

        # Step 3: Create fine-tune job
        job = openai.FineTune.create(
            training_file=upload.id,
            model="openai.gpt-oss-20b-1:0"
            # model="openai.gpt-oss-20b-1:0" || "gpt-4o-mini"
        )

        return {"status": "training_started", "job_id": job.id, "training_file": upload.id}

    except Exception as e:
        print(f"Error training model: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
