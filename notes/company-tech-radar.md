# 📡 Company Tech Radar: Practical Concepts to Master

Use this dashboard to list every tool, framework, library, and AI concept you hear or use in your company's projects.
Whenever you see a technology at work, add it here, learn it from first principles, and create a "Teacher's Guide" for it.

---

## 📋 The Tracker

| Concept / Technology | What It Does (In 1 Line) | Where It Fits | Status | Deep Dive Link |
| :--- | :--- | :--- | :---: | :--- |
| **Embeddings** | Translates words/ideas into coordinate vectors | GenAI / NLP | 🟢 Mastered | [`04-generative-ai-llms/01-embeddings/`](../04-generative-ai-llms/01-embeddings/) |
| **Vector Database** | High-speed storage for searching embeddings (e.g. Pinecone, Chroma, Qdrant) | GenAI / Storage | 🟡 Up Next | [`04-generative-ai-llms/03-vector-databases/`](../04-generative-ai-llms/03-vector-databases/) |
| **RAG (Retrieval-Augmented Gen)** | Gives an LLM relevant company docs before it answers | GenAI / Search | ⚪ Queued | [`04-generative-ai-llms/02-rag/`](../04-generative-ai-llms/02-rag/) |
| **Docker** | Packages code + dependencies into a portable container | MLOps Core | ⚪ Queued | *TBD* |
| **FastAPI** | High-speed Python framework for serving ML model APIs | Model Serving | ⚪ Queued | *TBD* |
| **MLflow** | Tracks parameters, metrics, and models across training runs | MLOps Tracking | ⚪ Queued | *TBD* |

---

## 💡 How To Use This Workflow
1. **Notice a term at work:** e.g., someone mentions *"We need to store this in ChromaDB"* or *"We need a LangChain agent"*.
2. **Add it to this table.**
3. **Ask Antigravity (or research):** *"Explain this to me like I am going to teach it tomorrow."*
4. **Create a `README.md` and a runnable `demo.py`** in the appropriate folder using [`notes/concept-template.md`](./concept-template.md).
5. **Check it off!**
