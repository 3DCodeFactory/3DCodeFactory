"""Build a reusable, task-free Linux generation image for one benchmark."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from agent import VERSION

BASE = """FROM node:22.17.0-bookworm-slim AS node
FROM python:3.12-slim-bookworm
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
ENV DISABLE_AUTOUPDATER=1 PATH=/opt/blender:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends bash ca-certificates curl xz-utils ffmpeg xvfb xauth procps libx11-6 libxi6 libxfixes3 libxrender1 libxxf86vm1 libxkbcommon0 libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri libsm6 libice6 libdbus-1-3 libgomp1 libfontconfig1 libglib2.0-0 fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm && npm i -g @anthropic-ai/claude-code@VERSION
RUN pip install --no-cache-dir numpy scipy pillow
"""
P3D = """ENV EGL_PLATFORM=surfaceless
COPY p3d /opt/p3d
RUN pip install --no-cache-dir '/opt/p3d[all]' && python -c "from p3dbench.compile.exporter import _get_threejs_package_root as check; assert check()[0]"
"""
CODE = """RUN curl -fsSL https://download.blender.org/release/Blender5.0/blender-5.0.0-linux-x64.tar.xz -o /tmp/b.tar.xz && mkdir /opt/blender && tar -xJf /tmp/b.tar.xz --strip-components=1 -C /opt/blender && rm /tmp/b.tar.xz
RUN blender --version | grep -F 'Blender 5.0.0'
"""
GYM = """COPY blender /opt/blender
RUN blender -b --factory-startup --python-exit-code 1 --python-expr 'import bpy, infinigen; assert bpy.app.version[:2] == (3,6)'
"""


def recipe(benchmark, repo, runtime, directory):
    if benchmark == "blenderworld":
        src = repo / "blenderworld/harbor_assets"
        for name in ("install_blender.sh", "mcp_bridge.py", "blender_startup.py",
                     "requirements-tools.txt", "LICENSE"):
            shutil.copyfile(src / name, directory / name)
        text = (src / "Dockerfile.agent").read_text()
        if "claude-code@2.1.220" not in text or "COPY inputs/" not in text:
            raise ValueError("Use the pinned BlenderWorld checkout")
        text = text.replace("2.1.220", VERSION).replace("COPY inputs/ /workspace/inputs/", "")
    else:
        text = BASE.replace("VERSION", VERSION)
        if benchmark == "p3d":
            dst = directory / "p3d"
            shutil.copytree(repo / "p3dbench", dst / "p3dbench",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for name in ("pyproject.toml", "README.md", "LICENSE"):
                shutil.copyfile(repo / name, dst / name)
            text += P3D
        elif benchmark == "3dcodebench":
            text += CODE
        elif benchmark == "blendergym":
            if not runtime or not (runtime / "blender").is_file():
                raise ValueError("Pass --blender-runtime with a portable Linux Blender 3.6 + Infinigen install")
            shutil.copytree(runtime, directory / "blender", symlinks=True)
            text += GYM
        else:
            raise ValueError(benchmark)
    return text + f'\nRUN test "$(claude --version)" = "{VERSION} (Claude Code)"\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["blenderworld", "p3d", "3dcodebench", "blendergym"])
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--blender-runtime", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "Dockerfile"
        file.write_text(recipe(args.benchmark, args.repo, args.blender_runtime, Path(tmp)))
        subprocess.run(["docker", "build", "--platform", "linux/amd64", "-t",
                        f"code3d-{args.benchmark}:cc{VERSION}", tmp], check=True, timeout=None)


if __name__ == "__main__":
    main()
