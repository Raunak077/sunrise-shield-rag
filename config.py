import os
from dotenv import load_dotenv

load_dotenv()  # reads .env locally; on Colab the key comes from Secrets

DATA_PATH = "data"
DB_PATH = os.getenv("DB_PATH", "chroma_db")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
K = 4
SCORE_THRESHOLD = 0.0   # calibrated in Step 16

REFUSAL = "I don't have enough information in the policy handbook to answer that."
DISCLAIMER = ("ℹ️ General information from the Sunrise Shield handbook, "
              "not legal or financial advice. Your policy schedule prevails over this handbook.")

# Reranker (second retrieval stage)
USE_RERANKER = os.getenv("USE_RERANKER", "1") == "1"
CANDIDATES = 10   # how many chunks the vector search hands to the reranker
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
