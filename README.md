# 🏛️ AI & MLOps Vault

> A curated, first-principles knowledge vault, engineering portfolio, and teaching curriculum tracking **Artificial Intelligence**, **Deep Learning**, and **Production MLOps (Machine Learning Operations)**.

[![GitHub Profile](https://img.shields.io/badge/GitHub-NithinPathikonda-181717?style=flat&logo=github)](https://github.com/NithinPathikonda)
[![Roadmap Progress](https://img.shields.io/badge/Progress-In%20Progress-blue?style=flat)](#%EF%B8%8F-learning-roadmap--progress)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

---

## 🎯 Objectives & Vision
1. **Master the ML/DL Core**: Solidify foundations in mathematics, statistical learning, deep neural architectures, and modern generative AI/LLMs.
2. **End-to-End MLOps Mastery**: Move beyond Jupyter notebooks to build reproducible, production-grade ML pipelines: data versioning, experiment tracking, automated CI/CD, scalable serving, and real-time monitoring.
3. **Build & Ship Real Projects**: Maintain a portfolio of production-ready machine learning microservices and applications.
4. **Consistency**: Document daily/weekly progress, key takeaways, architectural diagrams, and research paper summaries.

---

## 🧭 Repository Structure

```tree
ai-mlops-vault/
├── 01-foundations/              # Math, Linear Algebra, Statistics, Python & Data Stack
├── 02-machine-learning/         # Supervised, Unsupervised, Feature Engineering & Classical ML
├── 03-deep-learning/            # PyTorch, CNNs, RNNs, Attention & Transformers
├── 04-generative-ai-llms/       # LLM APIs, Prompt Engineering, RAG, Fine-Tuning, AI Agents
├── 05-mlops-core/               # Modules below are planned, not started
│   ├── 01-data-versioning/      # DVC, LakeFS, Feature Stores (Feast)
│   ├── 02-experiment-tracking/  # MLflow, Weights & Biases (W&B)
│   ├── 03-containerization/     # Docker, Container Best Practices for ML
│   ├── 04-model-serving/        # FastAPI, TorchServe, Triton, vLLM, Ray Serve
│   ├── 05-orchestration/        # Prefect, Airflow, Kubeflow Pipelines
│   ├── 06-cicd-automation/      # GitHub Actions, CML, Automated Testing
│   └── 07-monitoring-observability/ # Drift Detection (Evidently AI), Prometheus, Grafana
├── tests/                       # Checks that every lesson's code works
├── projects/                    # End-to-end capstone & portfolio projects
├── notes/                       # Daily/weekly learning log and technical notes
├── resources/                   # Curated books, research papers, cheat sheets, bookmarks
├── ROADMAP.md                   # Comprehensive curriculum roadmap
├── PROGRESS.md                  # Milestone & syllabus completion tracker
└── .gitignore
```

---

## ▶️ Runnable Lessons

Each lesson has a plain-English guide and a pure-Python demo. No installs needed (Python 3.9+).

| Lesson | Run it |
| :--- | :--- |
| [Gradient Descent](./01-foundations/01-gradient-descent/) | `python3 01-foundations/01-gradient-descent/gradient_descent.py` |
| [Embeddings](./04-generative-ai-llms/01-embeddings/) | `python3 04-generative-ai-llms/01-embeddings/demo.py` |
| [RAG](./04-generative-ai-llms/02-rag/) | `python3 04-generative-ai-llms/02-rag/rag_from_scratch.py` |
| [Vector Databases](./04-generative-ai-llms/03-vector-databases/) | `python3 04-generative-ai-llms/03-vector-databases/vector_store.py` |

Run all the tests with `python3 -m unittest discover tests`.

---

## 🗺️ Learning Roadmap & Progress

| Phase | Domain | Core Tech / Concepts | Status |
| :---: | :--- | :--- | :---: |
| **01** | **Foundations** | Linear Algebra, Multivariable Calculus, Probability, NumPy, Pandas | 🟡 In Progress |
| **02** | **Classical ML** | Scikit-learn, XGBoost/LightGBM, Feature Engineering, Cross-Validation | ⚪ Queued |
| **03** | **Deep Learning** | PyTorch, Backpropagation, CNNs, Sequence Models, Transformers | ⚪ Queued |
| **04** | **GenAI & LLMs** | Prompt Engineering, RAG (LangChain/LlamaIndex), LoRA/QLoRA, Agents | ⚪ Queued |
| **05** | **MLOps Lifecycle** | DVC, MLflow, Docker, FastAPI, GitHub Actions, Evidently AI | ⚪ Queued |
| **06** | **Cloud & Scaling** | AWS SageMaker / GCP Vertex AI, Kubernetes (K8s), Ray, Triton | ⚪ Queued |

*See [ROADMAP.md](./ROADMAP.md) for the detailed topic-by-topic syllabus and [PROGRESS.md](./PROGRESS.md) for daily checkboxes.*

---

## 🛠️ Tech Stack & Tooling

- **Languages:** Python, SQL, Bash
- **ML & DL Frameworks:** PyTorch, Scikit-Learn, Hugging Face Transformers
- **Data & Pipelines:** DVC, Pandas, Polars, DuckDB
- **Tracking & Registry:** MLflow, Weights & Biases
- **Serving & APIs:** FastAPI, Uvicorn, Docker, vLLM
- **CI/CD & DevOps:** GitHub Actions, CML, Docker Compose, Kubernetes
- **Monitoring:** Evidently AI, Prometheus, Grafana

---

## 📓 Learning Log & Daily Notes
All daily entries, experiment write-ups, and paper notes are recorded under [`notes/`](./notes/):
- [📡 Company Tech Radar (Workplace Concepts Tracker)](./notes/company-tech-radar.md)
- [Teacher's Concept Template](./notes/concept-template.md)
- [Daily Log Template & Entries](./notes/daily-log.md)
- [Curated Masterclass Courses for Teaching](./resources/curated-courses.md)
- [Reading List & Paper Summaries](./resources/books-and-papers.md)

---

## 📬 Contact & Links
- **Author:** Nithin Pathikonda
- **GitHub:** [@NithinPathikonda](https://github.com/NithinPathikonda)
