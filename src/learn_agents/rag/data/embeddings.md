# Free local embeddings

`sentence-transformers/all-MiniLM-L6-v2` is a small embedding model that runs
on CPU for free. No API key is required. It maps text to 384-dimensional
vectors so similar meanings land near each other.

LangChain wraps it as `HuggingFaceEmbeddings` from `langchain-huggingface`.
Normalize embeddings when using cosine similarity.
