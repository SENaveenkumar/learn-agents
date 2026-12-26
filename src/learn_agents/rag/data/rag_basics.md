# RAG basics

RAG means Retrieval-Augmented Generation. You store documents as vectors
(embeddings). When the user asks a question, you retrieve the most similar
chunks and give them to the LLM as context so it answers from your data
instead of guessing.

Typical pipeline: load documents → split into chunks → embed with a model →
store in a vector database → retrieve top-k → generate an answer.
