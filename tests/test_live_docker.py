"""Exercise shell argument forwarding without Docker or model construction."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_entrypoint_preserves_cli_arguments(tmp_path):
    executable = tmp_path / "python"
    executable.write_text('#!/usr/bin/env bash\nprintf "<%s>\\n" "$@"\n')
    executable.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
               TMPDIR=str(tmp_path / "temp"), LIAMSAM_RFDETR_CACHE_DIR=str(tmp_path / "detector"),
               MPLCONFIGDIR=str(tmp_path / "mpl"))
    result = subprocess.run(["bash", str(ROOT / "docker/live-liam_sam.entrypoint.sh"),
                             "--sam2-checkpoint", "/models/path with spaces.pt", "--tracked-classes", "1"],
                            env=env,capture_output=True,text=True,check=True)
    assert result.stdout.splitlines() == ["<-m>","<liam_sam.live>","<--sam2-checkpoint>",
                                           "</models/path with spaces.pt>","<--tracked-classes>","<1>"]


def test_entrypoint_custom_command_and_build_script_syntax(tmp_path):
    env = dict(os.environ, TMPDIR=str(tmp_path / "temp"),
               LIAMSAM_RFDETR_CACHE_DIR=str(tmp_path / "detector"),MPLCONFIGDIR=str(tmp_path / "mpl"))
    result = subprocess.run(["bash",str(ROOT / "docker/live-liam_sam.entrypoint.sh"),"printf","%s","hello"],
                            env=env,capture_output=True,text=True,check=True)
    assert result.stdout == "hello"
    subprocess.run(["bash","-n",str(ROOT / "docker/build-live-liam_sam.sh"),
                    str(ROOT / "docker/live-liam_sam.entrypoint.sh")],check=True)
