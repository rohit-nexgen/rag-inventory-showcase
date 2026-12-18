"""rag_inventory: offline-first RAG retrieval, prompt chains, and evaluation for the inventory showcase.

Built by LangMind (LLM/RAG logic). Runs fully offline by default with deterministic
local embeddings (TF-IDF) and a local deterministic chat model that implements
LangChain's BaseChatModel interface. OpenAI via langchain-openai is optional and
only used when explicitly requested.
"""

__version__ = "0.1.0"
SYNTHETIC_LABEL = "SYNTHETIC DATA - generated for demo purposes, not real inventory"
