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
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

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

def router(state: AgentState) -> str:
    """
    Router function that decides the flow based on message content and state.
    Returns the next node to execute.
    Only called after keyword extraction and relation checking.
    """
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
graph.add_node("checkRelation", check_message_relation)
graph.add_node("extractKeywords", extract_fitness_keywords)
graph.add_node("router", lambda state: state)  # Pass-through node for final routing
graph.add_node("simple_response", simple_response)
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

# For messages that need analysis
graph.add_edge("extractKeywords", "checkRelation")
graph.add_edge("checkRelation", "router")

# Final routing based on analysis results
graph.add_conditional_edges(
    "router",
    router,  # Final routing function
    {
        "rag_processing": "rag_processing"
    }
)

# Both paths converge at assistantMessage
graph.add_edge("simple_response", "assistantMessage")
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

