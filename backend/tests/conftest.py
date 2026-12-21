import os
import tempfile

# Keep test output out of the real storage folder. Must run before app imports.
os.environ["STORAGE_DIR"] = tempfile.mkdtemp(prefix="tiv_test_")
os.environ["OLLAMA_URL"] = "http://ollama.test"
