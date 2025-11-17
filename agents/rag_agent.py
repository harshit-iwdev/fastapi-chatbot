from typing import TypedDict, List, Optional
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_anthropic import ChatAnthropic
from langchain_community.vectorstores import Pinecone as LCPinecone
from langchain_openai import OpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START, END
from pinecone import Pinecone as PineconeClient, ServerlessSpec
from dotenv import load_dotenv
import os
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import asyncio
from sqlalchemy import text

# Ensure project root is on sys.path so `app` module can be imported when running directly
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.db import engine
from app.config import settings

load_dotenv()

# ✅ Initialize Claude
llm = ChatAnthropic(
    model="claude-3-sonnet-20240229",
    temperature=0.3,
)

# ✅ Initialize Pinecone client (v3) and ensure index exists
pc = PineconeClient(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX")
region = os.getenv("PINECONE_REGION", "us-east-1")

if not index_name:
    raise RuntimeError("PINECONE_INDEX is not configured")
try:
    pc.describe_index(name=index_name)
except Exception:
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region=region)
    )

# ✅ Connect LangChain to Pinecone (supported API)
embeddings = OpenAIEmbeddings()
vectorstore = LCPinecone.from_existing_index(index_name=index_name, embedding=embeddings)

# ✅ Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ✅ Define Agent State
class AgentState(TypedDict):
    messages: List[BaseMessage]
    keywords: List[str]
    related_messages: Optional[List[dict]]  # Store related previous messages with similarity scores
    needs_rag: bool  # Flag to determine if RAG retrieval is needed
    needs_db_query: bool  # Flag to determine if DB query is needed
    db_query_result: Optional[str]  # Store DB query results
    error: Optional[str]  # Store any errors that occur
    route: Optional[str]  # Store routing decision

FITNESS_KEYWORDS = {
    "workout","exercise","training","cardio","strength","hypertrophy","mobility","stretch","stretching",
    "yoga","pilates","run","running","jog","jogging","walk","walking","cycle","cycling","bike","biking",
    "hiit","tabata","crossfit","powerlifting","weightlifting","weights","dumbbell","barbell","kettlebell",
    "squat","deadlift","bench","press","overhead","pullup","pushup","row","lunge","plank","core","abs",
    "glutes","hamstrings","quads","calves","shoulders","back","chest","biceps","triceps",
    "sets","reps","rest","volume","intensity","rpe","1rm","progressive","overload","warmup","cooldown",
    "recovery","foam","roller","foamrolling","stretch","flexibility","endurance","vo2","sleep",
    "nutrition","protein","creatine","hydration","electrolytes","calorie","calories","deficit","surplus",
    "steps","heart","rate","hr","zone","zones","metcon","conditioning"
}

def extract_fitness_keywords(state: AgentState) -> AgentState:
    user_message = state["messages"][0].content.lower()
    # simple tokenization
    tokens = [t.strip(".,!?;:()[]{}\"'") for t in user_message.split()]
    # stem-ish normalization for common verb forms
    normalized = set()
    for t in tokens:
        if t.endswith("ing") and len(t) > 5:
            normalized.add(t[:-3])
        if t.endswith("ed") and len(t) > 4:
            normalized.add(t[:-2])
        normalized.add(t)
    found = sorted({tok for tok in normalized if tok in FITNESS_KEYWORDS})
    state["keywords"] = found
    if found:
        print(f"\nKeywords: {found}")
    else:
        print("\nKeywords: []")
    return state

# Legacy process node - kept for backward compatibility
def process(state: AgentState) -> AgentState:
    """Legacy process function - use rag_processing instead"""
    return rag_processing(state)

def userMessage(state: AgentState) -> AgentState:
    user_message = state["messages"][0].content
    print(f"\nUser: {user_message}")
    return state

def msgBreakDown(state: AgentState) -> AgentState:
    user_message = state["messages"][0].content
    print(f"\nMsg Breakdown: {user_message.split(' ')}")
    return state

def assistantMessage(state: AgentState) -> AgentState:
    # Get the last message (should be AI response)
    if state["messages"]:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage):
            print(f"\nAssistant: {last_message.content}")
    return state

def check_message_relation(state: AgentState) -> AgentState:
    """
    Check if the latest user message relates to any previous messages (user or AI).
    Uses semantic similarity via embeddings.
    Only runs if RAG is needed (skips for simple messages to avoid quota issues).
    """
    # Skip if we don't need RAG (simple messages)
    if not state.get("needs_rag", True):
        state["related_messages"] = []
        print("\nRelated Messages: [] (skipped for simple message)")
        return state
    
    if len(state["messages"]) < 2:
        # First message, nothing to compare
        state["related_messages"] = []
        print("\nRelated Messages: [] (first message)")
        return state
    
    # Get the latest user message
    latest_message = state["messages"][0]
    if not isinstance(latest_message, HumanMessage):
        state["related_messages"] = []
        return state
    
    try:
        latest_text = latest_message.content
        latest_embedding = np.array(embeddings.embed_query(latest_text)).reshape(1, -1)
        
        # Compare with all previous messages (skip the first one which is the latest)
        related = []
        similarity_threshold = 0.6  # Adjust this threshold as needed
        
        for i, prev_msg in enumerate(state["messages"][1:], start=1):
            try:
                prev_text = prev_msg.content
                prev_embedding = np.array(embeddings.embed_query(prev_text)).reshape(1, -1)
                
                # Calculate cosine similarity
                similarity = cosine_similarity(latest_embedding, prev_embedding)[0][0]
                
                if similarity >= similarity_threshold:
                    msg_type = "user" if isinstance(prev_msg, HumanMessage) else "assistant"
                    related.append({
                        "index": i,
                        "type": msg_type,
                        "content": prev_text,
                        "similarity": float(similarity)
                    })
            except Exception as e:
                # Skip this message if embedding fails (e.g., quota error)
                print(f"\n[Warning] Could not process message {i} for similarity: {str(e)}")
                continue
        
        # Sort by similarity (highest first)
        related.sort(key=lambda x: x["similarity"], reverse=True)
        state["related_messages"] = related
        
        if related:
            print(f"\nRelated Messages ({len(related)} found):")
            for rel in related[:3]:  # Show top 3
                print(f"  [{rel['type']}] (similarity: {rel['similarity']:.3f}): {rel['content'][:100]}...")
        else:
            print("\nRelated Messages: [] (no related messages found)")
    
    except Exception as e:
        # Handle quota errors or other API errors gracefully
        error_msg = str(e)
        if "quota" in error_msg.lower() or "insufficient" in error_msg.lower():
            print(f"\n[Warning] Quota/API limit reached. Skipping message relation check.")
            state["related_messages"] = []
        else:
            print(f"\n[Warning] Error checking message relation: {error_msg}")
            state["related_messages"] = []
    
    return state

def early_router(state: AgentState) -> str:
    """
    Early router that checks for simple messages BEFORE expensive operations.
    This prevents quota errors for simple greetings.
    """
    user_message = state["messages"][0].content.lower().strip()
    
    # Check for greeting/simple queries that don't need RAG
    greetings = ["hi", "hello", "hey", "thanks", "thank you", "bye", "goodbye", "thanks!", "thank you!"]
    if any(greeting in user_message for greeting in greetings) and len(user_message.split()) < 5:
        state["route"] = "simple_response"
        state["needs_rag"] = False
        print("\n[Early Router] → Simple response (skipping expensive operations)")
        return "simple_response"
    
    # For other messages, we need to analyze further
    state["needs_rag"] = True
    print("\n[Early Router] → Needs analysis (proceeding to keyword extraction)")
    return "analyze"

def smart_db_decision(state: AgentState) -> str:
    """
    Use AI to intelligently determine if database query is needed for a proper response.
    Analyzes the user message and extracted keywords to make an informed decision.
    """
    user_message = state["messages"][0].content
    keywords = state.get("keywords", [])
    
    # Build context for AI decision
    keywords_str = ", ".join(keywords) if keywords else "none"
    
    decision_prompt = f"""You are a routing assistant that decides whether to query the application's PostgreSQL database to answer a user.

User Message: "{user_message}"
Extracted Keywords: {keywords_str}

Available database domains:
- chat_sessions: user conversation history
- knowledge_base: stored knowledge content
- food_logs / meal_logs: food, calorie, nutrition tracking
- wellness_journals: reflections, mood, feelings, mental health journals
- health_metrics: weight, blood pressure, heart rate, labs, measurements
- intake_logs: medications, supplements, drugs, alcohol or other intake
- sleep_patterns: sleep times, quality, duration, habits

Determine if the user is asking about any personal history, logs, journals, health data, sleep/eating patterns, or statistics that require pulling data from these tables.

Respond with ONLY one word: "yes" if a database query is needed, "no" if not needed."""

    try:
        print("\n[Smart DB Decision] → Consulting AI to determine if DB query is needed...")
        # decision_response = llm.invoke([{"role": "user", "content": decision_prompt}])
        # decision = decision_response.content.strip().lower()
        
        # needs_db = "yes" in decision or "true" in decision
        needs_db = True
        
        if needs_db:
            state["needs_db_query"] = True
            print(f"[Smart DB Decision] → AI determined: DB query NEEDED")
            return "query_db"
        else:
            state["needs_db_query"] = False
            print(f"[Smart DB Decision] → AI determined: DB query NOT needed")
            return "skip_db"
    
    except Exception as e:
        # Fallback to keyword-based detection if AI fails
        print(f"\n[Smart DB Decision] → AI decision failed, using fallback: {str(e)}")
        return detect_db_query_need_fallback(state)

def detect_db_query_need_fallback(state: AgentState) -> str:
    """
    Fallback keyword-based detection if AI decision fails.
    """
    user_message = state["messages"][0].content.lower()
    
    db_query_keywords = [
        "history", "previous", "past", "earlier", "before", "last",
        "session", "conversation", "chat history", "my messages",
        "what did i", "what did we", "show me", "list", "get",
        "retrieve", "fetch", "find", "search", "query",
        "knowledge", "stored", "saved", "database", "db", "postgres",
        "food", "meal", "diet", "calorie", "nutrition", "protein", "carb", "fat",
        "journal", "diary", "entry", "reflection", "mood",
        "health", "metric", "weight", "blood", "pressure", "heart rate", "lab",
        "medication", "drug", "alcohol", "intake", "supplement",
        "sleep", "rest", "bedtime", "wake", "insomnia", "sleep pattern"
    ]
    
    needs_query = any(keyword in user_message for keyword in db_query_keywords)
    state["needs_db_query"] = needs_query
    # state["needs_db_query"] = True
    
    if needs_query:
        print(f"[Fallback DB Detection] → Database query needed")
        return "query_db"
    else:
        print(f"[Fallback DB Detection] → No database query needed")
        return "skip_db"

async def list_available_tables(conn) -> str:
    """
    List all available tables in the database.
    """
    try:
        result = await conn.execute(
            text("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public' 
                ORDER BY table_name
            """)
        )
        tables = [row[0] for row in result.fetchall()]
        return ", ".join(tables) if tables else "No tables found"
    except Exception:
        return "Unable to list tables"

async def table_exists(conn, table_name: str, schema: str = "public") -> bool:
    """
    Check if a table exists in the database.
    """
    try:
        result = await conn.scalar(
            text("""
                SELECT EXISTS (
                    SELECT FROM information_schema.tables 
                    WHERE table_schema = :schema 
                    AND table_name = :table_name
                )
            """),
            {"schema": schema, "table_name": table_name}
        )

        # result = await conn.scalar(
        #     text("""SELECT EXISTS (SELECT FROM information_schema.tables 
        #             WHERE table_schema = 'public' 
        #             AND table_name = 'food_logs')"""),
        # )
        print(result, "---result---335")
        return bool(result)
    except Exception:
        print("---exception---337")
        return False

async def query_database_async(query_type: str, user_message: str, user_id: Optional[str] = None) -> str:
    """
    Async function to query PostgreSQL database.
    Returns formatted string with query results.
    """
    try:
        async with engine.begin() as conn:

            if query_type == "chat_history":
                # Query chat sessions
                if not await table_exists(conn, "chat_sessions"):
                    return "Chat history table not found in database."
                
                if user_id:
                    result = await conn.execute(
                        text("""SELECT message, response, created_at 
                            FROM chat_sessions 
                            WHERE user_id = :user_id 
                            ORDER BY created_at DESC 
                            LIMIT 10"""),
                        {"user_id": user_id}
                    )
                else:
                    result = await conn.execute(
                        text("""SELECT message, response, created_at 
                            FROM chat_sessions 
                            ORDER BY created_at DESC 
                            LIMIT 10""")
                    )
                
                rows = result.fetchall()
                if rows:
                    history = []
                    for row in rows:
                        history.append(f"User: {row[0]}\nAssistant: {row[1]}\nTime: {row[2]}")
                    return "\n\n".join(history)
                else:
                    return "No chat history found."
            
            elif query_type == "knowledge_base":
                # Query knowledge base content (without embeddings)
                if not await table_exists(conn, "knowledge_base"):
                    return "Knowledge base table not found in database."
                
                result = await conn.execute(
                    text("""SELECT content 
                        FROM knowledge_base 
                        WHERE content ILIKE :search_term
                        LIMIT 5"""),
                    {"search_term": f"%{user_message[:50]}%"}
                )
                
                rows = result.fetchall()
                if rows:
                    knowledge = [row[0] for row in rows]
                    return "\n\n".join(knowledge)
                else:
                    return "No matching knowledge base entries found."
            
            elif query_type == "stats":
                # Get statistics
                result = await conn.execute(
                    text("""SELECT COUNT(*) as total_sessions,
                            COUNT(DISTINCT user_id) as unique_users
                        FROM chat_sessions""")
                )
                row = result.fetchone()
                if row:
                    return f"Total chat sessions: {row[0]}, Unique users: {row[1]}"
                return "No statistics available."

            elif query_type == "food_logs":
                table_name = "food_logs"
                
                # Check if table exists
                if not await table_exists(conn, table_name):
                    # Try alternative table names
                    alt_names = ["food_log", "meals", "meal_logs", "nutrition_logs"]
                    found_table = None
                    for alt_name in alt_names:
                        if await table_exists(conn, alt_name):
                            found_table = alt_name
                            break
                    
                    if not found_table:
                        return f"Food logs table not found. Available tables: {await list_available_tables(conn)}"
                    table_name = found_table
                
                # Try different column name variations
                try:
                    # Try with userId (camelCase)
                    if user_id:
                        result = await conn.execute(
                            text(f"""SELECT * FROM {table_name} 
                                WHERE "userId" = :user_id 
                                ORDER BY created_at DESC 
                                LIMIT 10"""),
                            {"user_id": user_id}
                        )
                    else:
                        result = await conn.execute(
                            text(f"""SELECT * FROM {table_name} 
                                ORDER BY created_at DESC 
                                LIMIT 10""")
                        )
                    rows = result.fetchall()
                except Exception:
                    # Fallback: try with user_id (snake_case)
                    try:
                        if user_id:
                            result = await conn.execute(
                                text(f"""SELECT * FROM {table_name} 
                                    WHERE user_id = :user_id 
                                    ORDER BY created_at DESC 
                                    LIMIT 10"""),
                                {"user_id": user_id}
                            )
                        else:
                            result = await conn.execute(
                                text(f"""SELECT * FROM {table_name} 
                                    ORDER BY created_at DESC 
                                    LIMIT 10""")
                            )
                        rows = result.fetchall()
                    except Exception as e:
                        return f"Error querying food logs: {str(e)}"
                
                if rows:
                    # Format rows based on available columns
                    logs = []
                    for row in rows:
                        # Convert row to dict-like access
                        row_dict = dict(row._mapping) if hasattr(row, '_mapping') else {}
                        log_str = f"Entry: {row_dict}"
                        logs.append(log_str)
                    return "\n\n".join(logs)
                return "No food log entries found."

            elif query_type == "journals":
                table_name = "wellness_journals"
                if not await table_exists(conn, table_name):
                    alt_names = ["journals", "journal_entries", "wellness_journal"]
                    found_table = None
                    for alt_name in alt_names:
                        if await table_exists(conn, alt_name):
                            found_table = alt_name
                            break
                    if not found_table:
                        return f"Journals table not found. Available tables: {await list_available_tables(conn)}"
                    table_name = found_table
                result = await conn.execute(
                    text(f"""SELECT entry_date, mood, highlights, reflections
                        FROM {table_name}
                        ORDER BY entry_date DESC
                        LIMIT 5""")
                )
                rows = result.fetchall()
                if rows:
                    journals = [
                        f"Date: {row[0]} | Mood: {row[1]}\nHighlights: {row[2]}\nReflections: {row[3]}"
                        for row in rows
                    ]
                    return "\n\n".join(journals)
                return "No journal entries found."

            elif query_type == "health_data":
                table_name = "health_metrics"
                if not await table_exists(conn, table_name):
                    alt_names = ["health_data", "health_metric", "metrics"]
                    found_table = None
                    for alt_name in alt_names:
                        if await table_exists(conn, alt_name):
                            found_table = alt_name
                            break
                    if not found_table:
                        return f"Health metrics table not found. Available tables: {await list_available_tables(conn)}"
                    table_name = found_table
                result = await conn.execute(
                    text(f"""SELECT recorded_at, metric_name, metric_value, unit
                        FROM {table_name}
                        ORDER BY recorded_at DESC
                        LIMIT 10""")
                )
                rows = result.fetchall()
                if rows:
                    metrics = [
                        f"{row[0]} | {row[1]}: {row[2]} {row[3]}"
                        for row in rows
                    ]
                    return "\n".join(metrics)
                return "No health metric entries found."

            elif query_type == "intake":
                table_name = "intake_logs"
                if not await table_exists(conn, table_name):
                    alt_names = ["intake", "substance_intake", "medication_logs"]
                    found_table = None
                    for alt_name in alt_names:
                        if await table_exists(conn, alt_name):
                            found_table = alt_name
                            break
                    if not found_table:
                        return f"Intake logs table not found. Available tables: {await list_available_tables(conn)}"
                    table_name = found_table
                result = await conn.execute(
                    text(f"""SELECT taken_at, intake_type, item, amount, notes
                        FROM {table_name}
                        ORDER BY taken_at DESC
                        LIMIT 10""")
                )
                rows = result.fetchall()
                if rows:
                    intake = [
                        f"{row[0]} | {row[1]} - {row[2]} ({row[3]}). Notes: {row[4]}"
                        for row in rows
                    ]
                    return "\n".join(intake)
                return "No intake records found."

            elif query_type == "sleep_patterns":
                table_name = "sleep_logs"
                if not await table_exists(conn, table_name):
                    alt_names = ["sleep", "sleep_data", "sleep_pattern", "sleep_patterns"]
                    found_table = None
                    for alt_name in alt_names:
                        if await table_exists(conn, alt_name):
                            found_table = alt_name
                            break
                    if not found_table:
                        return f"Sleep logs table not found. Available tables: {await list_available_tables(conn)}"
                    table_name = found_table
                result = await conn.execute(
                    text(f"""SELECT sleep_date, bedtime, wake_time, duration_hours, quality, notes
                        FROM {table_name}
                        ORDER BY sleep_date DESC
                        LIMIT 7""")
                )
                rows = result.fetchall()
                if rows:
                    sleep_logs = [
                        f"Date: {row[0]} | Duration: {row[3]} hrs | Quality: {row[4]}\nBedtime: {row[1]} | Wake: {row[2]} | Notes: {row[5]}"
                        for row in rows
                    ]
                    return "\n\n".join(sleep_logs)
                return "No sleep pattern entries found."
            
            else:
                return "Unknown query type."
    
    except Exception as e:
        return f"Database query error: {str(e)}"

def query_database(state: AgentState) -> AgentState:
    """
    Query PostgreSQL database based on user message.
    Synchronous wrapper for async database operations.
    """
    print(state, "---state---480")
    if not state.get("needs_db_query", False):
        state["db_query_result"] = None
        return state
    
    if not settings.DATABASE_URL:
        state["db_query_result"] = "Database not configured."
        print("\n[DB Query] → Database not configured")
        return state
    
    user_message = state["messages"][0].content.lower()
    print(user_message, "---user_message---491")
    # Determine query type based on message content
    query_type = "chat_history"  # default
    print(query_type, "---query_type---494")
    if any(word in user_message for word in ["knowledge", "stored", "saved", "content", "article"]):
        query_type = "knowledge_base"
    elif any(word in user_message for word in ["stat", "count", "total", "how many"]):
        query_type = "stats"
    elif any(word in user_message for word in [
        "food", "meal", "diet", "calorie", "nutrition", "food log", "meal log", "eating", "intake", "macros"
    ]):
        query_type = "food_logs"
    elif any(word in user_message for word in [
        "journal", "diary", "entry", "reflection", "mood", "mental", "feelings"
    ]):
        query_type = "journals"
    elif any(word in user_message for word in [
        "health data", "blood pressure", "heart rate", "weight", "metric", "measurements", "labs", "cholesterol"
    ]):
        query_type = "health_data"
    elif any(word in user_message for word in [
        "medication", "drug", "alcohol", "drink", "supplement", "intake log", "substance"
    ]):
        query_type = "intake"
    elif any(word in user_message for word in [
        "sleep", "bedtime", "wake", "rest", "insomnia", "sleep pattern", "sleep log"
    ]):
        query_type = "sleep_patterns"
    
    try:
        # Run async query in sync context
        result = asyncio.run(query_database_async(query_type, user_message))
        print(result, "---result---523")
        state["db_query_result"] = result
        print(f"\n[DB Query] → Query executed successfully ({query_type})")
        print(f"[DB Query] Result preview: {result[:200]}...")
    except Exception as e:
        error_msg = f"Database query failed: {str(e)}"
        state["db_query_result"] = error_msg
        state["error"] = error_msg
        print(f"\n[DB Query] ERROR: {error_msg}")
    
    return state

def analyze_db_results(state: AgentState) -> AgentState:
    """
    Analyze database query results using AI to extract insights and prepare
    a meaningful response for the user.
    """
    print(state, "---state---537")
    if not state.get("db_query_result"):
        print("\n[DB Analysis] → No DB results to analyze")
        return state
    
    db_result = state["db_query_result"]
    print(db_result, "---db_result---557")
    user_message = state["messages"][0].content
    print(user_message, "---user_message---559")
    # Check if DB result indicates an error or no data
    if "error" in db_result.lower() or "not found" in db_result.lower() or "not configured" in db_result.lower():
        print("\n[DB Analysis] → DB query had issues, skipping analysis")
        return state
    
    try:
        # Use LLM to analyze the database results
        analysis_prompt = f"""You are analyzing database query results to help answer a user's question.

User's Question: {user_message}

Database Query Results:
{db_result}

Please analyze this data and provide:
1. A summary of what the data shows
2. Key insights or patterns
3. A clear, user-friendly explanation

Keep the analysis concise but informative. Focus on what the user asked about."""

        print("\n[DB Analysis] → Analyzing database results with AI...", analysis_prompt)
        analysis_response = llm.invoke([{"role": "user", "content": analysis_prompt}])
        
        # Store the analyzed result
        analyzed_result = analysis_response.content
        state["db_query_result"] = analyzed_result  # Replace raw data with analyzed version
        
        print(f"[DB Analysis] → Analysis complete ({len(analyzed_result)} chars)")
        print(f"[DB Analysis] Preview: {analyzed_result[:150]}...")
        
    except Exception as e:
        error_msg = f"Error analyzing DB results: {str(e)}"
        print(f"\n[DB Analysis] ERROR: {error_msg}")
        state["error"] = error_msg
        # Keep original DB result if analysis fails
    
    return state

def router(state: AgentState) -> str:
    """
    Router function that decides the flow based on message content and state.
    Returns the next node to execute.
    Only called after keyword extraction and relation checking.
    """
    # Check if DB query was needed and executed - prioritize DB analysis path
    if state.get("needs_db_query") and state.get("db_query_result"):
        # Check if we should use DB-only response or combine with RAG
        user_message = state["messages"][0].content.lower()
        
        # If asking specifically about DB data, use DB analysis path
        if any(word in user_message for word in ["history", "previous", "past", "stored", "saved", "database", "stat"]):
            state["route"] = "db_analysis_response"
            state["needs_rag"] = False
            print(f"\n[Router] → DB analysis response (DB-focused query)")
            return "db_analysis_response"
        else:
            # Combine DB with RAG
            state["route"] = "rag_processing"
            state["needs_rag"] = True
            print(f"\n[Router] → RAG processing (with DB context)")
            return "rag_processing"
    
    # Check if keywords were found - if yes, use RAG
    if state.get("keywords") and len(state["keywords"]) > 0:
        state["route"] = "rag_processing"
        state["needs_rag"] = True
        print(f"\n[Router] → RAG processing (keywords found: {state['keywords']})")
        return "rag_processing"
    
    # Check if message relates to previous conversation
    if state.get("related_messages") and len(state["related_messages"]) > 0:
        state["route"] = "rag_processing"
        state["needs_rag"] = True
        print(f"\n[Router] → RAG processing (related to previous messages)")
        return "rag_processing"
    
    # Default: use RAG but with lower confidence
    state["route"] = "rag_processing"
    state["needs_rag"] = True
    print("\n[Router] → RAG processing (default)")
    return "rag_processing"

def db_analysis_response(state: AgentState) -> AgentState:
    """
    Generate a response based on analyzed database query results.
    This node processes DB data and creates a user-friendly response.
    """
    user_message = state["messages"][0].content
    db_result = state.get("db_query_result", "")
    
    if not db_result:
        # Fallback if no DB result
        state["messages"].append(AIMessage(content="I couldn't retrieve the information you requested from the database. Please try again or rephrase your question."))
        return state
    
    try:
        # Create a comprehensive response using the analyzed DB data
        response_prompt = f"""Based on the following database analysis, provide a clear and helpful response to the user's question.

User's Question: {user_message}

Database Analysis:
{db_result}

Provide a natural, conversational response that directly answers the user's question using the database information. Be concise but complete."""

        print("\n[DB Response] → Generating response from analyzed DB data...")
        response = llm.invoke([{"role": "user", "content": response_prompt}])
        
        state["messages"].append(AIMessage(content=response.content))
        state["error"] = None
        print(f"[DB Response] → Response generated successfully")
        
    except Exception as e:
        error_msg = f"Error generating DB response: {str(e)}"
        state["error"] = error_msg
        # Fallback response
        state["messages"].append(AIMessage(content=f"Based on the database information: {db_result[:500]}"))
        print(f"[DB Response] ERROR: {error_msg}")
    
    return state

def simple_response(state: AgentState) -> AgentState:
    """
    Handle simple queries without RAG retrieval.
    """
    user_message = state["messages"][0].content.lower()
    
    # Simple response logic
    if any(word in user_message for word in ["hi", "hello", "hey"]):
        response_text = "Hello! I'm here to help with your fitness and nutrition questions. What would you like to know?"
    elif any(word in user_message for word in ["thanks", "thank you"]):
        response_text = "You're welcome! Feel free to ask if you need anything else."
    elif any(word in user_message for word in ["bye", "goodbye"]):
        response_text = "Goodbye! Stay healthy and keep up the great work!"
    else:
        response_text = "I'm here to help! Could you tell me more about what you're looking for?"
    
    state["messages"].append(AIMessage(content=response_text))
    print(f"\n[Simple Response] {response_text}")
    return state

def rag_processing(state: AgentState) -> AgentState:
    """
    Process with RAG retrieval - enhanced version of the original process function.
    """
    try:
        user_message = state["messages"][0].content
        print(f"\n[RAG Processing] user_message: {user_message}")
        
        # Retrieve relevant docs from Pinecone
        relevant_docs = retriever.get_relevant_documents(user_message)
        print(f"[RAG Processing] Found {len(relevant_docs)} relevant documents")
        
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        # Build enhanced prompt with conversation context
        prompt_parts = ["Use the following context to answer accurately:\n", context]
        
        # Add database query results if available
        if state.get("db_query_result"):
            prompt_parts.append("\n\nDatabase Information:")
            prompt_parts.append(f"\n{state['db_query_result']}")
        
        # Add related messages context if available
        if state.get("related_messages") and len(state["related_messages"]) > 0:
            prompt_parts.append("\n\nPrevious conversation context:")
            for rel in state["related_messages"][:2]:  # Top 2 related messages
                prompt_parts.append(f"\n[{rel['type']}]: {rel['content'][:200]}")
        
        # Add keywords if found
        if state.get("keywords") and len(state["keywords"]) > 0:
            prompt_parts.append(f"\n\nRelevant topics: {', '.join(state['keywords'])}")
        
        prompt_parts.append(f"\n\nUser: {user_message}")
        
        full_prompt = "".join(prompt_parts)
        print(f'[RAG Processing] Prompt length: {len(full_prompt)} chars')
        
        response = llm.invoke([{"role": "user", "content": full_prompt}])
        state["messages"].append(AIMessage(content=response.content))
        state["error"] = None
        print(f'[RAG Processing] Response generated successfully')
        
    except Exception as e:
        error_msg = f"Error in RAG processing: {str(e)}"
        state["error"] = error_msg
        state["messages"].append(AIMessage(content="I apologize, but I encountered an error processing your request. Please try again."))
        print(f'[RAG Processing] ERROR: {error_msg}')
    
    return state


# ✅ LangGraph wiring with conditional orchestration
graph = StateGraph(AgentState)

# Add all nodes
graph.add_node("userMessage", userMessage)
graph.add_node("msgBreakDown", msgBreakDown)
graph.add_node("early_router", lambda state: state)  # Pass-through for early routing
graph.add_node("extractKeywords", extract_fitness_keywords)
graph.add_node("smartDbDecision", lambda state: state)  # AI-powered DB decision node
graph.add_node("queryDatabase", query_database)
graph.add_node("analyzeDbResults", analyze_db_results)  # Analyze DB query results
graph.add_node("checkRelation", check_message_relation)
graph.add_node("router", lambda state: state)  # Pass-through node for final routing
graph.add_node("simple_response", simple_response)
graph.add_node("db_analysis_response", db_analysis_response)  # Response based on DB analysis
graph.add_node("rag_processing", rag_processing)
graph.add_node("assistantMessage", assistantMessage)

# Define edges
graph.add_edge(START, "userMessage")
graph.add_edge("userMessage", "msgBreakDown")
graph.add_edge("msgBreakDown", "early_router")

# Early routing: check for simple messages BEFORE expensive operations
graph.add_conditional_edges(
    "early_router",
    early_router,  # Early routing function
    {
        "simple_response": "simple_response",
        "analyze": "extractKeywords"  # Continue to analysis
    }
)

# For messages that need analysis - new optimized flow
graph.add_edge("extractKeywords", "smartDbDecision")  # AI decides if DB needed

# Conditional routing: DB query path vs direct processing
graph.add_conditional_edges(
    "smartDbDecision",
    smart_db_decision,  # AI decision function
    {
        "query_db": "queryDatabase",  # If DB needed
        "skip_db": "checkRelation"    # If DB not needed, skip to relation check
    }
)

# DB query path (only if needed)
graph.add_edge("queryDatabase", "analyzeDbResults")  # Analyze DB results
graph.add_edge("analyzeDbResults", "checkRelation")  # Then check relations

# Continue to router after relation check (both paths converge here)
graph.add_edge("checkRelation", "router")

# Final routing based on analysis results
graph.add_conditional_edges(
    "router",
    router,  # Final routing function
    {
        "db_analysis_response": "db_analysis_response",
        "rag_processing": "rag_processing"
    }
)

# All paths converge at assistantMessage
graph.add_edge("simple_response", "assistantMessage")
graph.add_edge("db_analysis_response", "assistantMessage")
graph.add_edge("rag_processing", "assistantMessage")
graph.add_edge("assistantMessage", END)

agent = graph.compile()

# ✅ Run loop - maintain conversation history
conversation_history = []
user_input = input("Enter: ")
while user_input.lower() != "exit":
    # Add new user message to history
    conversation_history.insert(0, HumanMessage(content=user_input))
    
    # Invoke agent with full conversation history
    result = agent.invoke({
        "messages": conversation_history,
        "keywords": [],
        "related_messages": None,
        "needs_rag": True,
        "needs_db_query": False,
        "db_query_result": None,
        "error": None,
        "route": None
    })
    
    # Update conversation history with AI response
    conversation_history = result["messages"]
    
    user_input = input("Enter: ")




# # Upload your own documents into Pinecone

# from langchain_community.document_loaders import DirectoryLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter

# # Load your docs (PDF, MD, TXT, etc.)
# loader = DirectoryLoader("./data", glob="**/*.txt")
# documents = loader.load()

# # Split into chunks
# splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
# docs = splitter.split_documents(documents)

# # Embed and store in Pinecone
# vectorstore = Pinecone.from_documents(docs, embedding=embeddings, index_name=index_name)
# print("✅ Documents added to Pinecone successfully.")

