import json
import os
import time

import faiss
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

CORPUS_PATH = "data/corpus.json"
INDEX_PATH  = "data/my_index.faiss"
CHUNKS_PATH = "data/chunks.json"
COST_FILE   = "cost_tracker.json"


def track_cost(response, is_embedding=False):
    usage = response.usage
    if is_embedding:
        cost = usage.total_tokens * 0.02 / 1_000_000
    else:
        cost = (usage.prompt_tokens * 0.15 + usage.completion_tokens * 0.60) / 1_000_000
    if os.path.exists(COST_FILE):
        with open(COST_FILE) as f:
            data = json.load(f)
    else:
        data = {"total": 0.0}
    data["total"] += cost
    with open(COST_FILE, "w") as f:
        json.dump(data, f)
    print(f"This call: ${cost:.6f} | Team total: ${data['total']:.4f} / $5.00")


def load_corpus():
    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus = json.load(f)
    filtered = [entry for entry in corpus if entry["char_count"] >= 50]
    print(f"Loaded {len(corpus)} pages, kept {len(filtered)} after removing near-empty ones")
    return filtered


def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks


def chunk_corpus(corpus):
    chunks = []
    for entry in corpus:
        for chunk in chunk_text(entry["text"]):
            chunks.append({
                "text":   chunk,
                "page":   entry["page"],
                "source": entry["source"],
            })
    print(f"Got {len(chunks)} chunks total from {len(corpus)} pages")
    return chunks


def get_embeddings(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    track_cost(response, is_embedding=True)
    return [item.embedding for item in response.data]


def embed_chunks(chunks):
    texts = [c["text"] for c in chunks]
    embeddings = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        print(f"Embedding batch {i // 50 + 1} / {len(texts) // 50 + 1}...")
        embeddings.extend(get_embeddings(batch))
        time.sleep(0.3)
    return embeddings


if __name__ == "__main__":
    print("Loading corpus...")
    corpus = load_corpus()

    print("Chunking...")
    chunks = chunk_corpus(corpus)

    print(f"Embedding {len(chunks)} chunks, this will take a while...")
    embeddings = embed_chunks(chunks)

    vectors = np.array(embeddings).astype("float32")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    print(f"Done. Saved index ({index.ntotal} vectors) and chunks.")
    print("Share data/my_index.faiss and data/chunks.json with the team on Teams.")
    