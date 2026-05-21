#!/usr/bin/env python
"""Start the Streamlit Dashboard for Smart Knowledge Hub.

Usage:
    python scripts/start_dashboard.py
"""

import subprocess
import sys
from pathlib import Path

dashboard_path = Path(__file__).resolve().parent.parent / "src" / "observability" / "dashboard" / "app.py"

if not dashboard_path.exists():
    print(f"Dashboard not found: {dashboard_path}")
    sys.exit(1)

print(f"Starting dashboard: {dashboard_path}")
print("Open http://localhost:8501 in your browser.\n")

subprocess.run(
    [sys.executable, "-m", "streamlit", "run", str(dashboard_path)],
    check=False,
)
