# 🗄️ The Teacher's Guide: What is a Vector Database?

> **The Core Idea:** A normal database finds rows that *match* your query. **A vector database finds the items *closest in meaning* to it, and stays fast with millions of items.**

New to embeddings? Start with [that lesson](../01-embeddings/).

---

## 🧒 Level 1: The Library

- **Normal database:** "Give me the book with ID 4172." You get exactly that book.
- **Vector database:** "Give me books *like this one*." The librarian walks to the right section and picks the nearest matches.

The trick is the **sections**. Without them, the librarian would have to check every book in the building.

---

## 🔍 Level 2: What It Stores

| Part | Example | Used for |
| :--- | :--- | :--- |
| **ID** | `vacation-policy` | Finding the original document |
| **Vector** | `[0.9, 0.0, 0.1]` | Similarity search |
| **Metadata** | `{"team": "hr"}` | Filtering, such as only documents this user may see |

---

## ⚡ Level 3: Why It Is Fast (Approximate Search)

Comparing a query with every vector is exact but slow. An **index** skips most of them and accepts a few missed matches. Our demo uses a simple version of **IVF**: group the vectors, then search only the nearest groups.

With 5,000 random vectors in 50 groups, looking for the top 10:

| Groups searched | Vectors compared | Correct results found (recall) |
| ---: | ---: | ---: |
| 1 | 95 | 20% |
| 5 | 490 | 63% |
| 15 | 1,488 | 90% |
| 50 (all) | 5,000 | 100% |

**That is the trade-off: speed versus recall.** Random vectors are a hard case because they have no natural groups. Real embeddings cluster by topic, so they usually do better.

Many production databases use **HNSW** instead: a graph where you hop from neighbour to neighbour towards the query.

---

## 🏢 Level 4: Do You Need One?

- **A few thousand vectors:** a plain list or NumPy array is often enough.
- **Already using PostgreSQL:** try the `pgvector` extension first.
- **Millions of vectors, heavy filtering or high traffic:** look at a dedicated database such as Qdrant, Pinecone or Chroma.

---

## 🛠️ Level 5: Live Code Demo

```bash
python3 vector_store.py
```

## ❓ Common Student Questions

- **Q: Does the vector database create the embeddings?**
  **A:** That is a separate job, done by an embedding model. Some databases can call one for you.
- **Q: Can I mix vectors from two embedding models?**
  **A:** No. Each model has its own map, so the coordinates don't line up. If you change models, re-embed everything.

## 🧪 Try It Yourself
1. Change the number of groups to 10, then 500. What happens to speed and recall?
2. Replace the random centers with k-means centers. Does recall improve?
3. Swap the word counts in the [RAG lesson](../02-rag/) for real embeddings stored here.
