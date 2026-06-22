"""Pluggable launchers that turn a list of python args into a runnable command.

The orchestrator builds *host-relative* python invocations (interpreter + script + args). A
``Launcher`` is responsible for (a) translating host paths to wherever the code actually runs and
(b) wrapping the call appropriately (docker exec, ssh, or nothing).

Implemented now:
  * ``DockerLauncher`` -- runs inside the cf-lab container (the cf_lab setup runs everything in
    Docker). Mounts are declared as (host_prefix -> container_prefix) so paths in args are rewritten.
  * ``LocalLauncher`` -- runs directly with a host interpreter (future direct-host / cluster-node use).

Future: a RemoteLauncher (ssh/cluster submit) implements the same interface.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Default mount mapping for the cf_lab docker setup (verified from cf_lab/docker/compose.yaml +
# dr_forge/docker/compose.override.yaml). Longest host prefix wins.
DEFAULT_DOCKER_MOUNTS: tuple[tuple[str, str], ...] = (
    ("/home/nora-cf/cf/cf_lab", "/workspace/cf_lab"),
    ("/home/nora-cf/dr_forge", "/workspace/dr_forge"),
)


def _translate(path: str, mounts: tuple[tuple[str, str], ...]) -> str:
    """Map a host path into the container using the longest matching mount prefix."""
    for host_prefix, container_prefix in sorted(mounts, key=lambda m: len(m[0]), reverse=True):
        if path == host_prefix or path.startswith(host_prefix + os.sep):
            return container_prefix + path[len(host_prefix) :]
    return path  # not under a known mount -> assume already valid in target context


@dataclass(frozen=True)
class LocalLauncher:
    """Run directly on the host with a given interpreter. Paths are passed through unchanged."""

    python: str = "python"

    def translate_path(self, path: str) -> str:
        return path

    def build_command(self, py_args: list[str], *, env: dict[str, str] | None = None) -> list[str]:
        return [self.python, *py_args]

    def up_command(self) -> list[str] | None:
        return None


@dataclass(frozen=True)
class DockerLauncher:
    """Run inside the cf-lab container via ``docker compose exec``.

    ``compose_files`` are passed as repeated ``-f`` flags (base cf_lab compose + dr_forge override),
    so the container is brought up with the dr_forge mount present.
    """

    compose_files: tuple[str, ...]
    service: str = "cf-lab"
    python: str = "/isaac-sim/python.sh"
    """Isaac Sim's python wrapper (sets up Omniverse env). NOT plain ``python``."""
    mounts: tuple[tuple[str, str], ...] = DEFAULT_DOCKER_MOUNTS
    workdir: str = "/workspace/cf_lab"
    """Container working dir: cf_lab root, so ``import cli_args`` and ``logs/`` resolve like train.py."""

    def translate_path(self, path: str) -> str:
        return _translate(path, self.mounts)

    def _compose_prefix(self) -> list[str]:
        cmd = ["docker", "compose"]
        for f in self.compose_files:
            cmd += ["-f", f]
        return cmd

    def build_command(self, py_args: list[str], *, env: dict[str, str] | None = None) -> list[str]:
        translated = [self.translate_path(a) for a in py_args]
        cmd = [*self._compose_prefix(), "exec", "-T"]
        for key, val in (env or {}).items():
            cmd += ["-e", f"{key}={val}"]
        if self.workdir:
            cmd += ["-w", self.workdir]
        cmd += [self.service, self.python, *translated]
        return cmd

    def up_command(self) -> list[str]:
        """Idempotent command to (re)create the container WITH the dr_forge mount."""
        return [*self._compose_prefix(), "up", "-d"]


def default_docker_launcher(cf_lab_root: str = "/home/nora-cf/cf/cf_lab",
                            dr_forge_root: str = "/home/nora-cf/dr_forge") -> DockerLauncher:
    """Convenience constructor wiring the standard cf_lab + dr_forge compose files and mounts."""
    return DockerLauncher(
        compose_files=(
            f"{cf_lab_root}/docker/compose.yaml",
            f"{dr_forge_root}/docker/compose.override.yaml",
        ),
        mounts=((cf_lab_root, "/workspace/cf_lab"), (dr_forge_root, "/workspace/dr_forge")),
        workdir="/workspace/cf_lab",
    )
