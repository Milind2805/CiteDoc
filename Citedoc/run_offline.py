# run_offline.py
# Start the app in offline mode: documents, questions and answers stay on this computer.
#
#   ollama pull qwen3.5:4b       # once
#   python run_offline.py
import os
import subprocess
import sys
from pathlib import Path

os.environ["RAG_OFFLINE"] = "1"
import local_llm

try:
    local_llm.check()
except local_llm.LocalModelError as e:
    sys.exit(f"Cannot start offline mode: {e}")

print(f"Offline mode with {local_llm.LOCAL_MODEL}")
app = Path(__file__).resolve().parent / "app.py"
try:
    sys.exit(subprocess.call([
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.address", "localhost",            # not reachable from other computers
        "--browser.gatherUsageStats", "false",
        "--server.maxUploadSize", "100"]))
except KeyboardInterrupt:
    pass
