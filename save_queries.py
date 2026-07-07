import ollama
import numpy as np

queries = [
    "search_query: What is Hill Cipher?",
    "search_query: What is Cipher Vernam?",
    "search_query: What is bacteria?",
    "search_query: What is Polyalphabetic Substitution Cipher?",
    "search_query: Explain different approaches of keyless transposition cipher.",
    "search_query: What is a Residue class?",
    "search_query: Describe the modern block cipher.",
    "search_query: Who is the Prime Minister of India?",   
]

vectors=ollama.embed(
  model='hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:Q4_K_S',
  input=queries,
).embeddings

vectors = np.array(vectors)[:,:512]

normalized_queries = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

np.save(".save/queries.npy", normalized_queries)