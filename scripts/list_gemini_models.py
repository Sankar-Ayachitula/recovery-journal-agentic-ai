"""List the Gemini models your API key can use, so the configs name real IDs.

  python scripts/list_gemini_models.py
"""
import os

import _path  # noqa: F401
from dotenv import load_dotenv


def main():
    load_dotenv()
    from google import genai
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if not actions or "generateContent" in actions:
            print(m.name.removeprefix("models/"))


if __name__ == "__main__":
    main()
