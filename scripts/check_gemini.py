"""Check your Gemini API key and find the model names it can use.

    python scripts/check_gemini.py

Model names change often (older Flash-Lite models are shut down on a schedule), so run this first.
It lists the Flash-Lite and embedding models your key can see, then makes one tiny chat call and one
tiny embedding call with the models configured in .env so you know the whole path works.
"""
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def main() -> int:
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        print("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        return 2
    client = OpenAI(api_key=key, base_url=os.getenv("GEMINI_BASE_URL", DEFAULT_BASE_URL), max_retries=0, timeout=30)

    try:
        names = sorted(m.id.removeprefix("models/") for m in client.models.list())
    except Exception as exc:
        print(f"Could not list models: {exc}")
        return 1
    print("Flash-Lite models your key can use:")
    for name in names:
        if "flash-lite" in name or "flash_lite" in name:
            print("   ", name)
    print("Embedding models your key can use:")
    for name in names:
        if "embedding" in name:
            print("   ", name)

    chat_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    embed_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    ok = True
    try:
        reply = client.chat.completions.create(model=chat_model, messages=[{"role": "user", "content": "Reply with the single word: ready"}])
        print(f"\nchat model {chat_model!r}: OK -> {reply.choices[0].message.content.strip()!r}")
    except Exception as exc:
        ok = False
        print(f"\nchat model {chat_model!r}: FAILED -> {exc}\n   Pick a name from the list above and set GEMINI_MODEL in .env")
    try:
        vec = client.embeddings.create(model=embed_model, input=["hello"], encoding_format="float").data[0].embedding
        print(f"embedding model {embed_model!r}: OK -> {len(vec)} dimensions")
    except Exception as exc:
        ok = False
        print(f"embedding model {embed_model!r}: FAILED -> {exc}\n   Set GEMINI_EMBEDDING_MODEL in .env to a name from the list above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
