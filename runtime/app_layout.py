"""Process-local paths, inherited by training and evaluation subprocesses."""
from workspace import Workspace

WORKSPACE = Workspace.resolve()
PROJECT_DIR = WORKSPACE.root
EXPORTS_DIR = WORKSPACE.exports
RANKING_CSV = WORKSPACE.ranking
RESOURCES_DIR = WORKSPACE.resources
TEACHER_DIR = WORKSPACE.teacher
MLX_TEACHER_DIR = TEACHER_DIR / "mlx-8bit"
TORCH_TEACHER_DIR = TEACHER_DIR / "transformers"
