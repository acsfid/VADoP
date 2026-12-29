import os
import sys
import types


def pytest_configure():
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    fake_unsloth = types.ModuleType("unsloth")
    fake_unsloth.FastLanguageModel = object
    fake_unsloth.FastVisionModel = object
    sys.modules["unsloth"] = fake_unsloth
