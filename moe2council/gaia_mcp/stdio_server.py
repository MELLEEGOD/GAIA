"""One newline-delimited JSON-RPC connection to a loopback GAIA server."""
import argparse
import json
import sys

from ..tool_calls import strict_json
from .client import endpoint, http_post
from .protocol import error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080/mcp")
    target = endpoint(parser.parse_args().url)
    legacy = False
    for line in sys.stdin.buffer:
        uid = None
        try:
            body = strict_json(line.decode())
            uid = body.get("id")
            if body["method"] == "initialize":
                legacy = True
            reply = http_post(target, body, 180, legacy)
            if "id" not in body:
                continue
        except (ValueError, KeyError, AttributeError, TypeError):
            reply = error(uid, -32600, "Invalid MCP message")
        except OSError:
            reply = error(uid, -32603, "GAIA unavailable")
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
