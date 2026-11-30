"""Time one tiny call to a model, to check the key, the model ID and the speed.

  python scripts/ping_model.py gemini-3.8-flash
"""
import sys
import time

import _path  # noqa: F401
from dotenv import load_dotenv

from harness.llm import make_client


def main():
    load_dotenv()
    model = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.8-flash"
    client = make_client(model, 0.0, 256)
    t0 = time.time()
    r = client.complete("You are a helpful assistant.", [{"role": "user", "content": "Say hello in five words."}])
    print(f"{model}: {time.time() - t0:.1f}s, {r.input_tokens} in / {r.output_tokens} out tokens")
    print(f"reply: {r.text!r}")


if __name__ == "__main__":
    main()
