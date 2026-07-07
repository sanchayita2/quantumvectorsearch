import json
import ollama
import numpy as np

with open(".save/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

for i in range(len(chunks)):
    chunks[i] = "search_document: " + chunks[i]

embeddings = ollama.embed(
    model='hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:Q4_K_S',
    input=chunks
).embeddings

embeddings = np.array(embeddings)[:,:512]

normalized_embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

np.save(".save/embeddings.npy", normalized_embeddings)