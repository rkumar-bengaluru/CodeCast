"""The OmniVoice worker's start, with stand-ins for torch and the model: no graphics card, no download."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

from codecast.voice.voicefile import WORKERS_DIR

STANDINS = """
    import json, os, sys, types

    did = []
    torch = types.ModuleType("torch")
    torch.__version__, torch.float16, torch.float32 = "0", "f16", "f32"
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: did.append("release"))
    torch.backends = types.SimpleNamespace()

    class OmniVoice:
        sampling_rate = 24000

        @classmethod
        def from_pretrained(cls, *a, **k):
            did.append("load")
            return cls()

        def create_voice_clone_prompt(self, **k):
            did.append("read the reference")
            return "prompt"

    class Package(types.ModuleType):
        def __getattr__(self, name):  # what the setting is at the moment the worker imports the model
            if name == "OmniVoice":
                did.append("kernels " + os.environ.get("USE_HUB_KERNELS", "unset"))
                return OmniVoice
            raise AttributeError(name)

    sys.modules.update(torch=torch, omnivoice=Package("omnivoice"), numpy=types.ModuleType("numpy"),
                       soundfile=types.ModuleType("soundfile"))
    sys.path.insert(0, sys.argv[1])
    import omnivoice_worker as w

    w._protocol.progress = lambda *a, **k: None
    w.Handler().hello(json.loads(sys.argv[2]))
    print("DID " + json.dumps(did), file=sys.stderr)
"""


def _start(voice: dict, **env) -> list[str]:
    base = {k: v for k, v in os.environ.items() if k != "USE_HUB_KERNELS"}
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(STANDINS), str(WORKERS_DIR), json.dumps(voice)],
                       capture_output=True, text=True, env={**base, **env}, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(next(x for x in r.stderr.splitlines() if x.startswith("DID "))[4:])


CLONE = {"reference": "ref.wav", "reference_text": "Hello."}


def test_the_card_is_released_once_the_reference_is_read():
    assert _start({"device": "cuda", **CLONE}) == ["kernels NO", "load", "read the reference", "release"]


@pytest.mark.parametrize("voice, did", [
    ({"device": "cpu", **CLONE}, ["kernels NO", "load", "read the reference"]),
    ({"device": "mps", **CLONE}, ["kernels NO", "load", "read the reference"]),
    ({"device": "cuda"}, ["kernels NO", "load"]),
])
def test_nothing_is_released_elsewhere_or_without_a_reference(voice, did):
    assert _start(voice) == did


def test_a_kernel_setting_already_made_is_kept():
    assert _start({"device": "cpu"}, USE_HUB_KERNELS="YES")[0] == "kernels YES"
