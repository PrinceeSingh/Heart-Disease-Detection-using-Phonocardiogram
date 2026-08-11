"""
Root conftest.py — ensures the project root is on sys.path so `import src`
works no matter where pytest is invoked from or how it's configured. This
mirrors the same fix used in app/dashboard.py (Streamlit has the identical
issue: it doesn't automatically add the project root to sys.path either).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
