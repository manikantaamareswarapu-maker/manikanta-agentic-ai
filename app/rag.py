import json
import os
import time

import faiss
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INDEX_PATH  = "data/my_index.faiss"
CHUNKS_PATH = "data/chunks.json"
COST_FILE   = "cost_tracker.json"

OOS_THRESHOLD = 0.40


def track_cost(response, is_embedding=False):
    usage = response.usage
    if is_embedding:
        cost = usage.total_tokens * 0.02 / 1_000_000
    else:
        cost = (usage.prompt_tokens * 0.15 + usage.completion_tokens * 0.60) / 1_000_000
    if os.path.exists(COST_FILE):
        with open(COST_FILE, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"total": 0.0}
    data["total"] += cost
    with open(COST_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return cost, data["total"]


def get_session_cost():
    if not os.path.exists(COST_FILE):
        return 0.0
    with open(COST_FILE, encoding="utf-8") as f:
        return json.load(f).get("total", 0.0)


def load_index():
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Index loaded: {index.ntotal} vectors, {len(chunks)} chunks")
    return index, chunks


def get_embeddings(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    track_cost(response, is_embedding=True)
    return [item.embedding for item in response.data]


def retrieve(query, index, chunks, k=5):
    query_vec = np.array(get_embeddings([query])).astype("float32")
    faiss.normalize_L2(query_vec)
    scores, indices = index.search(query_vec, k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < 0:
            continue
        result = dict(chunks[idx])
        result["score"] = float(scores[0][i])
        results.append(result)
    return results


def generate_answer(query, retrieved_chunks):
    context = "\n\n".join([
        f"[Source: {chunk['source']} p.{chunk['page']}]\n{chunk['text']}"
        for chunk in retrieved_chunks
    ])
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Answer the question based ONLY "
                    "on the provided context. If the context doesn't contain the "
                    "answer, say 'I don't have enough information to answer this.' "
                    "Always cite which source your answer comes from."
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}"
            }
        ],
        temperature=0,
        max_tokens=300,
    )
    track_cost(response)
    return response.choices[0].message.content


def rag_query(query, index, chunks, k=5):
    retrieved = retrieve(query, index, chunks, k=k)

    if not retrieved:
        return {
            "answer": "I don't know, this doesn't seem to be covered in the book.",
            "sources": [],
            "best_score": 0.0,
            "out_of_scope": True,
        }

    best_score = retrieved[0]["score"]

    if best_score < OOS_THRESHOLD:
        return {
            "answer": "I don't know, this doesn't seem to be covered in the book.",
            "sources": [],
            "best_score": best_score,
            "out_of_scope": True,
        }

    answer = generate_answer(query, retrieved)

    seen = set()
    sources = []
    for c in retrieved:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            sources.append({
                "source": c["source"],
                "page": c["page"],
                "score": round(c["score"], 4)
            })

    return {
        "answer": answer,
        "sources": sources,
        "best_score": round(best_score, 4),
        "out_of_scope": False,
    }