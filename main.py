import os
from typing import List, Dict, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# LangChain core + community
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_message_histories import ChatMessageHistory

load_dotenv()


GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# print("Loaded GROQ KEY =", os.getenv("GROQ_API_KEY"))


if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set. Put it in your .env file.")

# ---------- Embeddings + FAISS ----------

# Free, local embedding model
# You can change this to any sentence-transformers model you like
# ---------- Embeddings + FAISS + Preloaded MediBooker Knowledge ----------

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --- MediBooker Knowledge Base ---
MEDIBOOKER_KB = [
    "MediBooker is a medical appointment booking platform that connects patients with doctors based on specialization, availability, and location. Patients can browse specializations, view doctor profiles, check available time slots, and book appointments instantly.",
    "Patients can log in, browse medical specializations, filter doctors, view available slots, and book appointments. They receive confirmation notifications and can view upcoming and past appointments anytime.",
    "Doctors have a dashboard to manage their profile, specialization, consultation fees, experience, and working hours. They can create time slots, manage availability, and view appointment schedules.",
    "Administrators manage doctors, patients, specializations, approvals, reports, announcements, and system settings. Admins can verify doctors, configure rules, manage FAQs, and oversee the platform.",
    "MediBooker uses time-slot-based scheduling. Slots are usually 15–30 minutes. Slots cannot overlap. When a slot is booked, it becomes unavailable for others. Doctors can block or free slots anytime.",
    "Patients can book appointments up to 30 days in advance. Same-day bookings are allowed only if the slot is at least one hour away. Patients may cancel 12–24 hours before the appointment. Missing the window leads to a no-show status.",
    "If payments are enabled, MediBooker supports collecting fees using Razorpay, Stripe, or Cash on Visit. Refunds follow the cancellation rules. Test mode uses dummy transactions for development.",
    "MediBooker supports many specializations including Cardiology, Dermatology, Pediatrics, Orthopedics, Neurology, Gynecology, ENT, Nephrology, Oncology, and General Medicine.",
    "Appointment details include doctor, patient, date, slot time, mode (online or clinic), status (pending, confirmed, cancelled, completed, no-show), and payment status. Doctors can add notes after completion.",
    "FAQ: How to book? Search specialization → Select doctor → Choose slot → Confirm. How to cancel? Cancel before the cancellation window. What if no slots? Choose another date or doctor. Are video calls supported? Only if doctor enables.",
    "MediBooker does not support emergency medical services. It is only for scheduled consultations. Platform cannot guarantee last-minute availability. Doctors are responsible for their profile accuracy.",
    "Core data models: User, Patient, Doctor, Appointment, Slot, Specialization. User has name, phone, and email. Doctors extend User with specialization, fees, experience, availability. Appointments connect doctor, patient, date, slot, and status.",
]

# Create vector store with MediBooker knowledge
vector_store = FAISS.from_texts(MEDIBOOKER_KB, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 5})


retriever = vector_store.as_retriever(search_kwargs={"k": 5})

# ---------- LLM (Groq) ----------

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="llama-3.3-70b-versatile",  # or any other Groq-supported model
    temperature=0.1,
)

# ---------- Prompt + Chain (no history yet) ----------

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a helpful, concise assistant for a medical booking application "
                "called MediBooker.\n\n"
                "You must answer ONLY using the given context. "
                "If the answer is not in the context, say you don't know.\n\n"
                "Context:\n{context}"
            ),
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

base_chain = prompt | llm | StrOutputParser()

# ---------- Chat history (memory) ----------

# session_id -> ChatMessageHistory
history_store: Dict[str, ChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in history_store:
        history_store[session_id] = ChatMessageHistory()
    return history_store[session_id]


chat_chain_with_history = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="question",  # which input key is treated as the user message
    history_messages_key="history",  # which key in the prompt holds history
)

# ---------- FastAPI models ----------


class IngestRequest(BaseModel):
    texts: List[str]
    metadatas: List[Dict[str, Any]] | None = None


class IngestResponse(BaseModel):
    added: int


class ChatRequest(BaseModel):
    session_id: str
    question: str


class ChatResponse(BaseModel):
    answer: str
    context_chunks: List[str]


# ---------- FastAPI app ----------

app = FastAPI(title="Groq + LangChain + FAISS Chatbot")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:5173"] if you want strict
    allow_credentials=True,
    allow_methods=["*"],  # IMPORTANT – allows OPTIONS
    allow_headers=["*"],
)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(req: IngestRequest):
    """
    Add documents into the FAISS vector store.

    Body:
    {
      "texts": ["doc1", "doc2", ...],
      "metadatas": [{...}, {...}]  // optional, same length as texts
    }
    """
    if req.metadatas and len(req.metadatas) != len(req.texts):
        raise HTTPException(
            status_code=400,
            detail="If 'metadatas' is provided, its length must equal 'texts' length.",
        )

    vector_store.add_texts(req.texts, req.metadatas)
    return IngestResponse(added=len(req.texts))


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Ask a question. The bot will:
      1. Retrieve relevant docs from FAISS using your question.
      2. Build a context string from those docs.
      3. Call Groq LLM with LangChain, including chat history.
    """
    # 1. Retrieve relevant documents from FAISS
    docs = retriever.invoke(req.question)
    if not docs:
        context_str = "No documents found in the knowledge base yet."
        context_chunks: List[str] = []
    else:
        context_chunks = [d.page_content for d in docs]
        context_str = "\n\n---\n\n".join(context_chunks)

    # 2. Run chain with history
    answer = chat_chain_with_history.invoke(
        {
            "context": context_str,
            "question": req.question,
        },
        config={"configurable": {"session_id": req.session_id}},
    )

    return ChatResponse(answer=answer, context_chunks=context_chunks)