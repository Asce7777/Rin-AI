import os

# Keep tests from writing conversation history into the real memory DB.
os.environ.setdefault("RIN_SESSION_PERSIST", "0")
