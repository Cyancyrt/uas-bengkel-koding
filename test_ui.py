"""Streamlit AppTest smoke test; requires `streamlit` package."""
from pathlib import Path
from streamlit.testing.v1 import AppTest
p=Path(__file__).resolve().parent/'app.py'
at=AppTest.from_file(str(p),default_timeout=45).run()
assert not at.exception,at.exception
assert len(at.tabs)==4
assert at.metric
print('PASS: Streamlit render; four tabs; metrics.')
