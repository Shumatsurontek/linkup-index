# CLAUDE.md

@AGENTS.md

## Claude Code only

- UI changes are verified by looking at them. With the app on port 8000:
  `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --hide-scrollbars --virtual-time-budget=4000 --window-size=1280,1400 --screenshot=.context/shot.png "http://127.0.0.1:8000/evaluation"`
  then Read the PNG. Headless Chrome will not go narrower than about 500 px: for a 390 px check,
  screenshot a local HTML file that embeds the page in a 390 px wide `<iframe>`.
- `.context/` is gitignored scratch space. Agent judgment drafts and screenshots go there, not in the tree.
