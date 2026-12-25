"""
RAG FROM SCRATCH: A Complete, Zero-Dependency Pipeline in Pure Python
Author: Nithin Pathikonda (AI & MLOps Vault)

Teaches the RAG cycle:
1. Ingestion of company documents
2. Chunking
3. Vector similarity calculation (Retrieval)
4. Prompt Augmentation
5. Answer Generation (optional, with --generate)

--generate sends the prompt to any OpenAI-compatible API. The defaults match the
personal-open-router proxy; override them with LLM_BASE_URL and LLM_MODEL.
"""

import argparse
import json
import math
import os
import re
import urllib.error
import urllib.request

# ==============================================================================
# 1. KNOWLEDGE BASE (Simulated Company Documents)
# ==============================================================================
COMPANY_DOCUMENTS = [
    {
        "id": "doc_hr_01",
        "title": "Employee Leave & Vacation Policy 2026",
        "text": "Full-time employees receive 20 days of paid annual leave per calendar year. Up to 5 unused leave days can be rolled over into the next year. Sick leave is separate and grants 10 paid days per year."
    },
    {
        "id": "doc_sec_02",
        "title": "Office Security & WiFi Access",
        "text": "Employees must connect to the 'Corp-Secure-5G' network using their corporate SSO credentials. Guest WiFi is 'Corp-Visitor' with password 'WelcomeSpring2026'. Never connect work laptops to public unsecured networks."
    },
    {
        "id": "doc_eng_03",
        "title": "Production Deployment & CI/CD Guidelines",
        "text": "Deployments to Kubernetes production clusters require at least two peer approvals on the GitHub pull request. Automated CI pipelines run unit tests and vulnerability scans before merging into main. Friday deployments are strictly prohibited without VP sign-off."
    },
    {
        "id": "doc_mlops_04",
        "title": "Machine Learning Model Monitoring Standards",
        "text": "All production ML microservices served via FastAPI must log prediction latency, input distributions, and confidence scores to Prometheus. Evidently AI runs daily scheduled drift detection jobs to alert on data drift."
    }
]


# ==============================================================================
# 2. VECTOR SIMILARITY ENGINE (Cosine Similarity on Word Frequencies)
# ==============================================================================
def tokenize(text):
    """Converts text to lowercase alphanumeric tokens."""
    return re.findall(r'\b[a-zA-Z0-9]+\b', text.lower())

def text_to_vector(tokens, vocabulary):
    """Converts a list of tokens into a numerical frequency vector matching the vocabulary."""
    return [tokens.count(word) for word in vocabulary]

def cosine_similarity(v1, v2):
    """Measures the angle between two frequency vectors."""
    dot_product = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(a * a for a in v1))
    mag2 = math.sqrt(sum(b * b for b in v2))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot_product / (mag1 * mag2)


def chunk_text(text, max_words=25, overlap_sentences=1):
    """Groups whole sentences into chunks, repeating the last one so context isn't cut off."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current = [], []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence]).split()) > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
        current.append(sentence)
    chunks.append(" ".join(current))
    return chunks


# ==============================================================================
# 3. THE RAG RETRIEVER
# ==============================================================================
class SimpleRAGSystem:
    def __init__(self, documents):
        # Every chunk keeps its document's id and title, so answers can cite the source
        self.chunks = [
            {"id": doc["id"], "title": doc["title"], "text": chunk}
            for doc in documents
            for chunk in chunk_text(doc["text"])
        ]
        # Build master vocabulary across all chunks
        all_tokens = []
        for doc in self.chunks:
            all_tokens.extend(tokenize(doc["text"]))
        self.vocabulary = sorted(list(set(all_tokens)))

        # Pre-compute chunk vectors (Simulating a Vector Database)
        self.doc_vectors = []
        for doc in self.chunks:
            vec = text_to_vector(tokenize(doc["text"]), self.vocabulary)
            self.doc_vectors.append(vec)

    def retrieve(self, query, top_k=2):
        """Finds the most relevant document chunks based on cosine similarity."""
        query_tokens = tokenize(query)
        query_vec = text_to_vector(query_tokens, self.vocabulary)

        scored_docs = []
        for i, doc in enumerate(self.chunks):
            score = cosine_similarity(query_vec, self.doc_vectors[i])
            if score > 0:  # No shared words means no evidence, so don't show it to the LLM
                scored_docs.append((score, doc))

        # Sort by similarity score descending
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return scored_docs[:top_k]

    def generate_augmented_prompt(self, query, top_k=2):
        """Constructs the prompt given to the LLM (Prompt Augmentation)."""
        retrieved_results = self.retrieve(query, top_k=top_k)
        
        context_blocks = []
        for score, doc in retrieved_results:
            context_blocks.append(f"[{doc['id']}: {doc['title']}]\n{doc['text']} (Match Score: {score:.3f})")

        combined_context = "\n\n".join(context_blocks) or "(No relevant documents found.)"

        prompt = f"""=== SYSTEM PROMPT ===
You are an enterprise AI assistant. Answer the user's question accurately using ONLY the context provided below. If the answer cannot be found in the context, state that you do not know. Cite the ID of each source you use in square brackets.

=== RETRIEVED CONTEXT ===
{combined_context}

=== USER QUESTION ===
{query}

=== FINAL RESPONSE ==="""
        return prompt, retrieved_results


# ==============================================================================
# 4. GENERATION (Optional LLM Call)
# ==============================================================================
def generate_answer(prompt):
    """Sends the prompt to an OpenAI-compatible chat API and returns the reply."""
    base_url = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps({
            "model": os.environ.get("LLM_MODEL", "openrouter/free"),
            "messages": [{"role": "user", "content": prompt}],
        }).encode(),
        headers={
            "Authorization": f"Bearer {os.environ.get('PROXY_API_KEY', '')}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"LLM request failed (HTTP {exc.code}): {exc.read().decode()[:300]}") from exc
    except OSError as exc:
        raise SystemExit(f"Could not reach {base_url}. Is the proxy running? ({exc})") from exc


# ==============================================================================
# 5. EXECUTION DEMO
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="RAG from scratch demo")
    parser.add_argument("question", nargs="?", help="ask your own question")
    parser.add_argument("--generate", action="store_true", help="send the prompt to an LLM")
    args = parser.parse_args()

    rag = SimpleRAGSystem(COMPANY_DOCUMENTS)

    queries = [args.question] if args.question else [
        "Can we deploy our code to Kubernetes on Friday afternoon?",
        "How many sick days do I get as an employee?",
        "How is data drift monitored for our FastAPI models?"
    ]

    print("=" * 75)
    print(" 🚀 RUNNING RAG FROM SCRATCH DEMO")
    print("=" * 75)

    for q in queries:
        print(f"\n🔍 USER QUERY: \"{q}\"")
        prompt, matches = rag.generate_augmented_prompt(q)

        for score, doc in matches:
            print(f"   -> Retrieved: {doc['title']} (Similarity: {score:.4f})")
        print("\n" + "-" * 40 + " AUGMENTED PROMPT SENT TO LLM " + "-" * 40)
        print(prompt)
        print("-" * 90)
        if args.generate:
            print(f"\n🤖 ANSWER: {generate_answer(prompt)}")


if __name__ == "__main__":
    main()
