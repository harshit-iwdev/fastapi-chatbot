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

# ✅ Define process node
def process(state: AgentState) -> AgentState:
    user_message = state["messages"][0].content
    print(f"user_message: {user_message}")
    # Retrieve relevant docs from Pinecone
    relevant_docs = retriever.get_relevant_documents(user_message)
    print(f"relevant_docs: {relevant_docs}")
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    print(f"context: {context}")
    # Add RAG context to Claude
    prompt = f"Use the following context to answer accurately:\n{context}\n\nUser: {user_message}"
    print(f'prompt: {prompt}')
    response = llm.invoke([{"role": "user", "content": prompt}])
    print(f'response: {response.content}')
    state["messages"].append(AIMessage(content=response.content))
    print(f'state: {state}')
    return state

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
    """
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
    
    latest_text = latest_message.content
    latest_embedding = np.array(embeddings.embed_query(latest_text)).reshape(1, -1)
    
    # Compare with all previous messages (skip the first one which is the latest)
    related = []
    similarity_threshold = 0.6  # Adjust this threshold as needed
    
    for i, prev_msg in enumerate(state["messages"][1:], start=1):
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
    
    # Sort by similarity (highest first)
    related.sort(key=lambda x: x["similarity"], reverse=True)
    state["related_messages"] = related
    
    if related:
        print(f"\nRelated Messages ({len(related)} found):")
        for rel in related[:3]:  # Show top 3
            print(f"  [{rel['type']}] (similarity: {rel['similarity']:.3f}): {rel['content'][:100]}...")
    else:
        print("\nRelated Messages: [] (no related messages found)")
    
    return state


# ✅ LangGraph wiring
graph = StateGraph(AgentState)
graph.add_node("userMessage", userMessage)
graph.add_node("msgBreakDown", msgBreakDown)
graph.add_node("checkRelation", check_message_relation)
graph.add_node("extractKeywords", extract_fitness_keywords)
graph.add_node("process", process)
graph.add_node("assistantMessage", assistantMessage)
graph.add_edge(START, "userMessage")
graph.add_edge("userMessage", "msgBreakDown")
graph.add_edge("msgBreakDown", "checkRelation")
graph.add_edge("checkRelation", "extractKeywords")
graph.add_edge("extractKeywords", "process")
graph.add_edge("process", "assistantMessage")
# graph.add_edge("extractKeywords", "assistantMessage")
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
        "related_messages": None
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

