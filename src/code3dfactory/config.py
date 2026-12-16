from pathlib import Path
from typing import Literal
import os
import tomllib
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Model(Strict):
    base_url: str = ""
    model: str
    api_key_env: str
    api_key_file_env: str = ""
    temperature: float = Field(default=1.0, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    max_tokens: int = Field(default=16384, gt=0)
    timeout_seconds: float = Field(default=300, gt=0)
    routing_headers: list[str] = []
    extra_body: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def no_override(self):
        reserved = {"messages", "model", "tools", "stream", "temperature", "top_p", "max_tokens"}
        if reserved & self.extra_body.keys():
            raise ValueError("extra_body cannot override standard request fields")
        if any("key" in k.lower() or "token" == k.lower() for k in self.extra_body):
            raise ValueError("Credentials must use environment or private file, not extra_body")
        return self

    def key(self):
        if self.api_key_file_env:
            path = Path(os.environ[self.api_key_file_env]).expanduser().resolve()
            if path.stat().st_mode & 0o077:
                raise ValueError("Credential file must be private (chmod 600)")
            return path.read_text().strip()
        value = os.environ.get(self.api_key_env, "")
        if not value:
            raise ValueError(f"Missing environment variable {self.api_key_env}")
        return value


class Sampling(Strict):
    max_rollouts: int = Field(default=6, ge=1, le=100)
    qualifying_required: int = Field(default=2, ge=1)
    dimension_floor: float = Field(default=0.5, ge=0, le=1)
    mean_floor: float = Field(default=0.6, ge=0, le=1)
    geometry_offsets: list[float] = [0, 0.006, 0.022, 0.052, 0.060]
    clip_visual: bool = True

    @model_validator(mode="after")
    def feasible(self):
        if self.qualifying_required > self.max_rollouts:
            raise ValueError("qualifying_required exceeds max_rollouts")
        if len(self.geometry_offsets) != 5 or any(not 0 <= x <= 1 for x in self.geometry_offsets):
            raise ValueError("geometry_offsets must contain five values in [0,1]")
        return self


class Synthesis(Strict):
    image_candidates: int = Field(default=3, ge=1)
    audit_revisions: int = Field(default=2, ge=0)
    image_size: str = "1536x1024"
    image_quality: str = "max"
    fewshot_count: int = Field(default=1, ge=0, le=2)
    blender_static_only: bool = True


class BlenderSolver(Strict):
    """Claude Code settings for Blender sampling in an isolated runtime."""
    effort: Literal["low", "medium", "high", "max"] = "max"
    permission_mode: Literal["default", "bypassPermissions"] = "default"
    max_turns: int | None = Field(default=None, ge=1)
    timeout_seconds: float | None = Field(default=None, gt=0)


class Runtime(Strict):
    backend: Literal["command", "docker"] = "command"
    scaffold: Literal["claude-code", "openai-tools"] = "claude-code"
    claude_code_version: str = "2.1.251"
    context_window: int = Field(default=1000000, ge=32768)
    compact_window: int = Field(default=393216, ge=16384)
    blender_solver: BlenderSolver | None = None
    blender_mcp_command: str = "/usr/local/bin/bw-blender-mcp"
    threejs_tools_doc: str = "/opt/code3d/TOOLS.md"
    commands: dict[str, list[str]] = Field(default_factory=dict)
    timeout_seconds: float = Field(default=7200, gt=0)
    docker_images: dict[str, str] = Field(default_factory=dict)
    agent_max_turns: int = Field(default=100, ge=1)
    tool_timeout_seconds: int = Field(default=300, ge=1)
    tool_output_chars: int = Field(default=40000, ge=1000)
    network: Literal["none", "bridge", "host"] = "bridge"
    max_image_bytes: int = Field(default=20000000, gt=0)

    def solver_settings(self, stage, backend):
        if self.scaffold == "claude-code" and backend == "blender" and stage == "sample":
            return self.blender_solver
        return None

    def uses_blender_mcp(self, stage, backend):
        return self.scaffold == "claude-code" and backend == "blender" and stage in {"collect", "verify"}

    @model_validator(mode="after")
    def valid_windows(self):
        if self.compact_window > self.context_window:
            raise ValueError("compact_window cannot exceed context_window")
        return self
    


class Execution(Strict):
    concurrency: int = Field(default=1, ge=1, le=128)
    request_retries: int = Field(default=0, ge=0, le=5)
    retry_backoff_seconds: float = Field(default=2, ge=0, le=60)
    routing_namespace: str = "code3dfactory"
    


class Config(Strict):
    schema_version: Literal[1] = 1
    assets: str = "assets"
    models: dict[str, Model]
    sampling: Sampling = Field(default_factory=Sampling)
    synthesis: Synthesis = Field(default_factory=Synthesis)
    runtime: Runtime = Field(default_factory=Runtime)
    execution: Execution = Field(default_factory=Execution)
    policy_label: str = "paper-defaults"

    @model_validator(mode="after")
    def required_models(self):
        if not {"synthesis", "image", "solver", "judge"} <= self.models.keys():
            raise ValueError("models requires synthesis, image, solver and judge")
        return self


def load(path):
    path = Path(path).resolve()
    cfg = Config.model_validate(tomllib.loads(path.read_text()))
    assets = Path(cfg.assets).expanduser()
    cfg.assets = str((path.parent / assets).resolve() if not assets.is_absolute() else assets.resolve())
    return cfg
