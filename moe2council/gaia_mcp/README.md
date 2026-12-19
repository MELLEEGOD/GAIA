# GAIA MCP bridge

Run from the repository root in the activated GAIA environment.

```powershell
python -m moe2council.http_server --gaia --port 8080 --mcp-config .\mcp.json
```

Omit `--mcp-config` to disable external tools. GAIA serves `POST /mcp` on loopback with or without a config. For IDEs using stdio, point the IDE at the same Python interpreter with these arguments.

```text
-m moe2council.gaia_mcp.stdio_server --url http://127.0.0.1:8080/mcp
```

The bridge shares the live session. `gaia_ask` takes a string `prompt` and optional booleans `enable_thinking` and `use_eagle3`. Sleep tools queue one job. Check `gaia://state` for completion.

## Trusted local tools

Example `mcp.json` for two existing local servers

```json
{
  "mcpServers": {
    "catalog": {"transport": "http", "url": "http://127.0.0.1:9001/mcp", "timeout": 5},
    "lookup": {"transport": "stdio", "command": "C:\\tools\\lookup.exe", "args": [], "timeout": 10}
  }
}
```

Only use a config you control. Each entry enables all tools that peer advertises. Commands run as your OS user and can access files independently of the built-in workspace sandbox. HTTP accepts loopback only and follows no redirects. Timeouts are seconds per RPC, default 10, maximum 180. A timeout does not undo external side effects.

Use `GET /v1/gaia/mcp/servers` to inspect discovery and `POST /v1/gaia/mcp/refresh` to reload the file and replace cached tools. Send `agent_mode: true` to chat completions to enable the combined registry. Names follow `mcp__catalog__search`. The combined name must fit the Hermes 64-character identifier format. Use the Phase 5C schema subset. Unsupported schemas fail discovery for that peer. The client reads a single listing up to 64 KiB per peer.

## Verification

With exclusive GPU access, run `python -u -m moe2council.gaia_mcp.verify_phase6b`. The default run includes the Phase 5C regression chain. Use `--serving` for just the four MCP gates.
