"""Root entrypoint for the Streamlit app (T6)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fcr.app.streamlit_app import main  # noqa: E402

main()
