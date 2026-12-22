"""Something to look at while the exported page wakes up (Python has to start in
the browser, 5 to 30 seconds). Added to the html after `marimo export html-wasm`;
it goes away by itself when the notebook's title appears.

    uv run python tools/cover.py site/index.html site/classic/index.html
"""

import sys
from pathlib import Path

COVER = """
<div id="ki-cover" role="status">
<style>
#ki-cover { position: fixed; inset: 0; z-index: 9999; background: #f4f0e8; color: #383b3e; display: flex;
  flex-direction: column; align-items: center; justify-content: center; gap: 22px; text-align: center;
  font: 13px/1.6 "IBM Plex Mono", ui-monospace, Menlo, Consolas, monospace; transition: opacity .6s; }
#ki-cover b { font: 400 64px/1 "Instrument Serif", Georgia, serif; }
#ki-cover i { width: 12px; height: 12px; border-radius: 50%; background: #c39a3e; animation: ki-beat 1.6s ease-in-out infinite; }
#ki-cover small { font-size: inherit; opacity: 0; transition: opacity 1s; }
@keyframes ki-beat { 0%, 100% { transform: scale(.6); opacity: .5; } 50% { transform: scale(1.25); opacity: 1; } }
@media (prefers-reduced-motion: reduce) { #ki-cover i { animation: none; } }
</style>
<b>Ki</b><i></i><span>waking up the cells</span><small>the first visit can take half a minute</small>
<script>
(() => {
  const cover = document.getElementById("ki-cover"), t0 = performance.now();
  const wait = setInterval(() => {
    const t = performance.now() - t0;
    if (t > 6000) cover.querySelector("small").style.opacity = 0.7;
    if (document.querySelector("h1") || t > 90000) {
      clearInterval(wait); cover.style.opacity = 0; cover.style.pointerEvents = "none";
      setTimeout(() => cover.remove(), 700);
    }
  }, 150);
})();
</script>
</div>
"""

if __name__ == "__main__":
    for path in map(Path, sys.argv[1:]):
        html = path.read_text(encoding="utf-8")
        if 'id="ki-cover"' in html:
            continue
        assert html.count("</body>") == 1, path
        path.write_text(html.replace("</body>", COVER + "</body>"), encoding="utf-8", newline="\n")
