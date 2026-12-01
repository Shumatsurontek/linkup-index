# CLAUDE.md

@AGENTS.md

## Claude Code only

- UI changes are verified by looking at them. With the app on port 8000:
  `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --hide-scrollbars --virtual-time-budget=8000 --window-size=1360,4300 --screenshot="$PWD/.context/shot.png" "http://127.0.0.1:8000/evaluation"`
  then Read the PNG. Give the Evaluation page a budget of at least 8000 ms or the capture is blank.
  Headless Chrome will not go narrower than about 500 px: for a 390 px check, screenshot a local
  HTML file that embeds the page in a 390 px wide `<iframe>`.
- A tall capture is unreadable when scaled down: crop it with `sips -c <height> <width> --cropOffset <y> 0`.
- `.context/` is gitignored scratch space. Judgment drafts and screenshots go there, not in the tree.
- A relevance pass is done blind: read `uv run newsearch pending`, never the Compare screen, before judging.
- `.mcp.json` registers this repo's own MCP server (`newsearch`). In a session opened here, its tools
  (`search`, `compare_indexes`, `disclose`, `benchmark`) query the local indexes: use them to answer
  "what does index X return for this request" instead of starting the HTTP server.
- Rust is in `indexer/`. `cargo` may not be on PATH in a non-login shell: it is in `~/.cargo/bin`.
