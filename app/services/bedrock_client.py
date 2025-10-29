import boto3, json, os

region = "us-east-1"
bedrock = boto3.client(
    "bedrock-runtime",
    region_name=region,
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)

def get_embedding(text: str):
    """Use Bedrock Titan Embeddings"""
    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v1",
        body=json.dumps({"inputText": text}),
    )
    body = json.loads(response["body"].read())
    return body["embedding"]

def ask_bedrock(prompt: str):
    """Use Claude model for chatbot"""
    response = bedrock.invoke_model(
        modelId="anthropic.claude-3-sonnet-20240229-v1:0",
        body=json.dumps({
            "prompt": f"Human: {prompt}\nAssistant:",
            "max_tokens": 300,
            "temperature": 0.7
        }),
    )
    body = json.loads(response["body"].read())
    return body.get("completion", "").strip()
