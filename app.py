"""ASGI entrypoint for the Student Helper Agent Streamlit interface.

Vercel's Python runtime looks for a top-level ASGI/WSGI callable named ``app``,
``application``, or ``handler`` in ``app.py``. Streamlit's ``st.App`` provides
an official ASGI wrapper around a normal Streamlit script, so ``app`` below is
that callable while the UI itself stays in ``streamlit_app.py``.

Local launch options (all serve the same UI):

* ``streamlit run app.py`` — Streamlit CLI detects the ``st.App`` instance.
* ``uvicorn app:app --port 8501`` — run it with any ASGI server.
* ``python app.py`` — calls ``app.run()`` under the main guard.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

# Resolve the UI script relative to this launcher (not the current working
# directory) so imports from Vercel's function runtime or any ASGI server work.
STREAMLIT_SCRIPT = Path(__file__).resolve().parent / "streamlit_app.py"

app = st.App(STREAMLIT_SCRIPT)


if __name__ == "__main__":
    app.run()
