# Environment Variables Required for `rag_agent.py`

## Required API Keys and Configuration

To run `rag_agent.py` to its maximum potential, you need the following environment variables in your `.env` file:

### 🔴 **REQUIRED** (Without these, the script will fail)

#### 1. **ANTHROPIC_API_KEY**
- **Purpose**: Used by `ChatAnthropic` (Claude LLM) for generating AI responses
- **Where it's used**: Line 18-21 in `rag_agent.py`
- **How to get**: 
  - Sign up at https://console.anthropic.com/
  - Create an API key in your account settings
- **Example**: `ANTHROPIC_API_KEY=sk-ant-api03-...`

#### 2. **OPENAI_API_KEY**
- **Purpose**: Used by `OpenAIEmbeddings` for generating text embeddings
- **Where it's used**: Line 41 in `rag_agent.py` (embeddings) and line 137, 146 (similarity checking)
- **How to get**:
  - Sign up at https://platform.openai.com/
  - Create an API key in your account settings
- **Example**: `OPENAI_API_KEY=sk-...`
- **Note**: This is used for embeddings, not chat completion. You can use a cheaper embedding model if needed.

#### 3. **PINECONE_API_KEY**
- **Purpose**: Authentication for Pinecone vector database
- **Where it's used**: Line 24 in `rag_agent.py`
- **How to get**:
  - Sign up at https://www.pinecone.io/
  - Get your API key from the dashboard
- **Example**: `PINECONE_API_KEY=pc-...`

#### 4. **PINECONE_INDEX**
- **Purpose**: Name of the Pinecone index to use for vector storage
- **Where it's used**: Line 25, 42 in `rag_agent.py`
- **How to get**: 
  - Create an index in Pinecone dashboard
  - Use the index name (e.g., "wise-mind-index")
- **Example**: `PINECONE_INDEX=wise-mind-index`
- **Note**: The script will auto-create the index if it doesn't exist (with dimension 1536)

### 🟡 **OPTIONAL** (Has defaults, but recommended to set)

#### 5. **PINECONE_REGION**
- **Purpose**: AWS region for Pinecone serverless index
- **Where it's used**: Line 26, 37 in `rag_agent.py`
- **Default**: `us-east-1`
- **Example**: `PINECONE_REGION=us-east-1`
- **Options**: `us-east-1`, `us-west-2`, `eu-west-1`, etc. (check Pinecone docs for available regions)

---

## Complete `.env` File Example

Create a `.env` file in the project root with:

```env
# Anthropic (Claude) - REQUIRED
ANTHROPIC_API_KEY=sk-ant-api03-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# OpenAI (Embeddings) - REQUIRED
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Pinecone - REQUIRED
PINECONE_API_KEY=pc-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
PINECONE_INDEX=wise-mind-index
PINECONE_REGION=us-east-1
```

---

## Feature Dependencies

### For **Maximum Potential**, you need all keys because:

1. **Simple Responses** (greetings): ✅ Works with just ANTHROPIC_API_KEY
   - But won't have conversation context

2. **Keyword Extraction**: ✅ Works without any API keys
   - Uses local string matching

3. **Message Relation Checking**: ❌ Requires OPENAI_API_KEY
   - Uses embeddings for semantic similarity
   - Without it: Will skip this feature (gracefully handled)

4. **RAG Processing**: ❌ Requires ALL keys:
   - **PINECONE_API_KEY + PINECONE_INDEX**: To retrieve relevant documents
   - **OPENAI_API_KEY**: To embed the query for retrieval
   - **ANTHROPIC_API_KEY**: To generate the final response

5. **Full Orchestration**: ❌ Requires ALL keys:
   - Early routing works without keys
   - But full RAG pipeline needs everything

---

## Cost Considerations

### API Usage:
- **OpenAI Embeddings**: ~$0.0001 per 1K tokens (text-embedding-ada-002)
- **Anthropic Claude**: ~$0.003 per 1K input tokens, ~$0.015 per 1K output tokens
- **Pinecone**: Free tier available, then pay-per-use

### Optimization Tips:
1. The early router prevents unnecessary API calls for simple messages
2. Message relation checking is skipped for simple messages (saves OpenAI API calls)
3. Consider using cheaper embedding models if cost is a concern

---

## Testing Your Setup

Run this to verify all keys are loaded:

```python
from dotenv import load_dotenv
import os

load_dotenv()

required_keys = [
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY", 
    "PINECONE_API_KEY",
    "PINECONE_INDEX"
]

missing = []
for key in required_keys:
    if not os.getenv(key):
        missing.append(key)

if missing:
    print(f"❌ Missing keys: {', '.join(missing)}")
else:
    print("✅ All required keys are set!")
```

---

## Troubleshooting

### "PINECONE_INDEX is not configured"
- Set `PINECONE_INDEX` in your `.env` file

### "insufficient_quota" errors
- Check your OpenAI API key has credits/quota
- Check your Anthropic API key has credits/quota
- The script handles this gracefully for simple messages

### Index creation fails
- Verify `PINECONE_API_KEY` is correct
- Check `PINECONE_REGION` is valid
- Ensure your Pinecone account has permission to create indexes

