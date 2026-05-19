from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the CareerMatch FastAPI app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise SystemExit("uvicorn/FastAPI are not installed. Run `pip install -r requirements.txt`.") from exc
    uvicorn.run("careermatch.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()

