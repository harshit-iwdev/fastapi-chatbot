# async def generate_bot_response(user_message: str) -> str:
#     # Placeholder logic — later replace with your actual chatbot model call
#     if "hi" in user_message.lower():
#         return "Hello there 🌱 How are you feeling today?"
#     return "I hear you. Can you tell me more about that?"




import json
import aioboto3
from app.config import settings

async def generate_bot_response(user_message: str) -> str:
    """
    Send message to AWS Bedrock model and return its response.
    """
    try:
        # Configure AWS credentials
        aws_kwargs = {
            "region_name": settings.AWS_REGION
        }
        
        # Add credentials if they are provided
        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            aws_kwargs.update({
                "aws_access_key_id": settings.AWS_ACCESS_KEY_ID,
                "aws_secret_access_key": settings.AWS_SECRET_ACCESS_KEY
            })
            
            # Add session token if provided (for temporary credentials)
            if settings.AWS_SESSION_TOKEN:
                aws_kwargs["aws_session_token"] = settings.AWS_SESSION_TOKEN
        
        print(f"Debug - Using region: {settings.AWS_REGION}")
        print(f"Debug - Model ID: {settings.BEDROCK_MODEL_ID}")
        
        session = aioboto3.Session(**aws_kwargs)

        async with session.client("bedrock-runtime") as client:
            # Use the correct format for OpenAI models in Bedrock
            request_body = {
                "messages": [
                    {
                        "role": "user",
                        "content": user_message
                    }
                ],
                "max_tokens": 200,
                "temperature": 0.7
            }

            response = await client.invoke_model(
                modelId=settings.BEDROCK_MODEL_ID,
                body=json.dumps(request_body),
                contentType="application/json",
                accept="application/json"
            )

            # Decode and parse
            result = await response["body"].read()
            result_json = json.loads(result)

            # For OpenAI models in Bedrock, extract text safely
            try:
                return result_json["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as e:
                # Log the actual response for debugging
                print(f"Debug - Full response: {result_json}")
                return "I'm here and listening 🌱, but something went wrong fetching my full response."
    
    except Exception as e:
        print(f"Debug - AWS Error: {str(e)}")
        return f"I'm here and listening 🌱, but I'm having trouble connecting to my AI brain right now. Error: {str(e)}"
