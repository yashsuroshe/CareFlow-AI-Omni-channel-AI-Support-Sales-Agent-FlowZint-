# 🤖 CareFlow AI — Multi-Agent RAG Customer Care Bot

> FlowZint AI Hackathon 2026 | Customer Care Bot Track

**CareFlow AI** is an intelligent, multi-agent customer care bot for e-commerce, powered by **Google Gemini 2.0 Flash**, **ChromaDB** vector search, and **RAG** (Retrieval-Augmented Generation). It classifies customer intent, routes queries to specialized sub-agents, retrieves relevant policy documents, and escalates to human agents when needed — all in real time.

---

## 📸 Screenshots

| Landing Page | Chat Interface | Analytics Dashboard |
|:---:|:---:|:---:|
| Hero + Features | Sentiment + Intent tags | KPIs + Distribution |

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Multi-Agent Architecture** | 4 specialized sub-agents: Orders, Returns, Complaints, FAQ |
| **Intent Classification** | Gemini-powered intent detection with entity extraction |
| **Sentiment Analysis** | Real-time sentiment scoring (-1.0 to 1.0) on every message |
| **RAG Knowledge Base** | Retrieval over 5 company policy documents via ChromaDB |
| **Graceful Escalation** | Multi-signal escalation: sentiment, confidence, turn count |
| **Conversation Memory** | Multi-turn context with session management |
| **Mock Order Database** | 20 realistic e-commerce orders for live demo |
| **Analytics Dashboard** | Containment rate, sentiment trends, intent distribution |
| **REST API with Swagger** | Auto-generated API docs via FastAPI |

---

## 🏗️ Architecture

```
User Message
    ↓
[1] Intent Classifier (Gemini → structured JSON)
    → intent, entities, sentiment, confidence
    ↓
[2] Escalation Check
    → sentiment < -0.6? confidence < 0.3? too many turns?
    ↓
[3] Agent Router → select sub-agent by intent
    ↓
[4] RAG Retrieval (ChromaDB)
    → embed query → top-5 similar policy chunks
    ↓
[5] Sub-Agent (Gemini 2.0 Flash)
    → system prompt + RAG context + history + entities → response
    ↓
[6] Response → user
```

---

## 🛠️ Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **Frontend** | Next.js 14 + Tailwind CSS | Modern SSR, great UI |
| **Backend** | Python FastAPI | Async, auto Swagger docs |
| **LLM** | Google Gemini 2.0 Flash | Free tier, fast, capable |
| **Vector DB** | ChromaDB (embedded) | Zero infrastructure |
| **Embeddings** | Gemini text-embedding-004 | Consistent with LLM |
| **Database** | SQLite + SQLModel | Zero setup for demo |
| **Language** | TypeScript + Python | Type safety across stack |

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.12+**
- **Node.js 18+**
- **Gemini API Key** (free at [ai.google.dev](https://ai.google.dev))

### 1. Clone & Setup Backend
```bash
git clone https://github.com/YOUR_USERNAME/careflow-ai.git
cd careflow-ai/backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: .\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 2. Start Backend
```bash
cd backend
python main.py
```
Backend runs at `http://localhost:8000`
- Swagger docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/health`

### 3. Setup & Start Frontend
```bash
cd frontend
npm install
npm run dev
```
Frontend runs at `http://localhost:3000`

---

## 📁 Project Structure

```
careflow-ai/
├── backend/
│   ├── main.py                    # FastAPI app entry point
│   ├── config.py                  # All constants & config
│   ├── models/
│   │   ├── schemas.py             # Pydantic request/response models
│   │   └── database.py           # SQLModel + SQLite setup
│   ├── agents/
│   │   ├── intent_classifier.py   # Intent + sentiment + entity extraction
│   │   ├── router.py             # Agent routing logic
│   │   ├── order_agent.py        # Order tracking sub-agent
│   │   ├── returns_agent.py      # Returns/refund sub-agent
│   │   ├── complaints_agent.py   # Complaints sub-agent
│   │   └── faq_agent.py          # General FAQ sub-agent
│   ├── rag/
│   │   ├── embeddings.py         # Gemini embedding wrapper
│   │   ├── vector_store.py       # ChromaDB operations
│   │   └── knowledge_loader.py   # Load docs into ChromaDB
│   ├── memory/
│   │   └── conversation.py       # Session memory manager
│   ├── escalation/
│   │   └── handler.py           # Escalation logic
│   └── data/
│       ├── seed_orders.json      # 20 mock orders
│       ├── seed_db.py            # Database seeder
│       └── knowledge_base/       # 5 policy documents
│
├── frontend/
│   └── src/
│       ├── app/
│       │   ├── page.tsx           # Landing page
│       │   ├── chat/page.tsx      # Chat interface
│       │   └── dashboard/page.tsx # Analytics dashboard
│       └── lib/
│           └── api.ts            # API client
│
└── README.md
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/session` | Create new chat session |
| `POST` | `/api/chat` | Send message & get AI response |
| `GET` | `/api/metrics` | Get analytics metrics |
| `GET` | `/api/health` | System health check |

### Example: Chat Request
```json
POST /api/chat
{
  "session_id": "uuid-string",
  "message": "Where is my order ORD-2026-001?"
}
```

### Example: Chat Response
```json
{
  "response": "Great news! Your order ORD-2026-001 has been delivered...",
  "intent": "order_tracking",
  "sentiment": 0.3,
  "confidence": 0.92,
  "escalated": false,
  "agent_used": "order_agent",
  "entities": {"order_id": "ORD-2026-001"},
  "session_id": "uuid-string"
}
```

---

## 🔑 Innovation Highlights

1. **Multi-Agent Routing** — Not a single-prompt chatbot. Intent classifier routes to 4 domain experts.
2. **RAG Grounding** — Every response is grounded in actual company policies, not hallucinated.
3. **Sentiment-Aware Escalation** — Multiple signals (sentiment, confidence, turn count) trigger human handoff.
4. **Structured LLM Output** — Gemini's `response_mime_type="application/json"` for reliable structured data.
5. **Context-Aware Memory** — Multi-turn conversations with session management and timeout handling.

---

## 📊 Evaluation Criteria Alignment

| Criteria (Weight) | How CareFlow Addresses It |
|---|---|
| **Model Innovation (30%)** | Multi-agent + RAG + sentiment analysis + structured output |
| **Real-World Applicability (25%)** | Solves real e-commerce care problems with mock data |
| **Technical Architecture (25%)** | Clean modular code, FastAPI auto-docs, Pydantic validation |
| **Documentation Clarity (20%)** | This README + architecture docs + Swagger + demo video |

---

## 👤 Author

Built for the FlowZint AI Hackathon 2026 by a solo developer with AI-assisted development.

---

## 📜 License

MIT License
