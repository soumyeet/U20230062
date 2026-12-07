import numpy as np, pandas as pd

MODEL = "BAAI/bge-base-en-v1.5"
REV = "70e8c52057794ed37381f7da00a03097927500a7"      # handout's pinned revision
CHUNK_WORDS = 180                                       # ~250 tokens, safely under the 512 limit

def chunks(text, n=CHUNK_WORDS):
    w = text.split()
    return [" ".join(w[i:i + n]) for i in range(0, len(w), n)] or [""]

def embed_docs(texts, encode):
    """Mean of chunk embeddings, re-normalised. `encode` maps list[str] -> (n, d) array."""
    out = []
    for t in texts:
        e = encode(chunks(t)); v = e.mean(0)
        out.append(v / (np.linalg.norm(v) + 1e-12))
    return np.vstack(out).astype("float32")

def main():
    from sentence_transformers import SentenceTransformer
    df = pd.read_csv("edgar_text.csv", dtype={"sic": str}).fillna({"text": ""})
    model = SentenceTransformer(MODEL, revision=REV, device="cpu")
    enc = lambda xs: model.encode(xs, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
    E = embed_docs(df.text.tolist(), enc)
    ext = df[["stock_id", "sic", "sic_desc", "form", "filing_date"]].copy()
    ext["has_text"] = (df.text.str.len() > 200).values
    ext["bge"] = list(E)                                 # list<float32> column
    ext.to_parquet("external.parquet", index=False)
    print("wrote external.parquet", ext.shape, "| rows with text:", int(ext.has_text.sum()))

if __name__ == "__main__":
    main()