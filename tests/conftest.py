import os
import tempfile
from pathlib import Path

# Entry-point imports initialize stores. Isolate them before test collection,
# and keep unit tests from loading personal .env settings or downloading models.
_test_data = Path(tempfile.mkdtemp(prefix="rin-tests-"))
os.environ.update({
    "PYTHON_DOTENV_DISABLED": "1",
    "RIN_AVATAR_ENABLED": "0",
    "RIN_MIC_AUDIO_PROFILE": "off",  # Hardware mocks use literal frame amplitudes; DSP tests enable it explicitly.
    "RIN_SESSION_PERSIST": "0",
    "RIN_RAG_ENABLED": "0",
    "RIN_MEMORY_PROVISIONAL_PROMOTE_DAYS": "0",
    "RIN_VOICE_ID_ENABLED": "0",
    "RIN_TOOL_PLUGINS": "",
    "RIN_PERCEPTION_HOME": "",  # No test may find, start or ask the real room camera.
    "RIN_AUTOMATION_ENABLED": "0",
    "RIN_JOB_TOOLS_ENABLED": "0",  # Job tools are registered explicitly by the tests that cover them.
    "RIN_STUDIO_TOOLS_ENABLED": "0",  # Likewise the video studio tools.
    "RIN_TRAINING_DATA_ENABLED": "0",
    "RIN_TRAINING_FEEDBACK_ENABLED": "0",
    "RIN_MEMORY_DB_DIR": str(_test_data / "memory"),
    "RIN_MEMORY_SQLITE_PATH": str(_test_data / "memory.db"),
    "RIN_VOICE_DB_DIR": str(_test_data / "voices"),
    "RIN_TRAINING_DATA_DIR": str(_test_data / "training"),
    "RIN_TOOLS_AUDIT_DIR": str(_test_data / "logs"),
    "RIN_TOOLS_WORKSPACE_DIR": str(_test_data / "workspace"),
    "RIN_IDENTITY_MAP_PATH": str(_test_data / "identity.json"),
})
