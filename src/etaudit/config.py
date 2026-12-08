"""Single owner of every path and constant in the project.

Nothing else in the codebase constructs a path or hardcodes a window length,
a class mapping or a split fraction. When a value here changes, every notebook
that depends on it changes with it, which is the point.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Repository root, resolved from this file's location so it works from a
# notebook, a test, or a script without any sys.path manipulation.
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT
    raw: Path = ROOT / "data" / "raw"
    interim: Path = ROOT / "data" / "interim"
    processed: Path = ROOT / "data" / "processed"
    figures: Path = ROOT / "reports" / "figures"
    reports: Path = ROOT / "reports"

    def ensure(self) -> None:
        """Create the writable directories. Never touches data/raw contents."""
        for p in (self.raw, self.interim, self.processed, self.figures):
            p.mkdir(parents=True, exist_ok=True)


PATHS = Paths()

# One seed for the whole project. Every stochastic call takes it explicitly;
# nothing relies on global numpy state.
SEED = 20261203

# --- VNAT source files (MIT Lincoln Laboratory) ------------------------------
# Public downloads, no credentials. See docs/data/vnat.md for the terms.
VNAT_BASE_URL = "https://archive.ll.mit.edu/datasets/vnat"
VNAT_DISTILLED = "VNAT_Dataframe_release_1.h5"
VNAT_FEATURES = "VNAT_Feature_Dataframe_release_1.h5"

#: Byte sizes of the published files, checked after download so a truncated
#: transfer fails loudly instead of producing a silently short window table.
VNAT_SIZES = {VNAT_DISTILLED: 1_045_436_008, VNAT_FEATURES: 9_005_973}

# --- Unit of prediction (Jorgensen et al. 2024, Section IV-A) ----------------

#: Length of one classification window in seconds: 4096 bins of 0.01 s.
WINDOW_SECONDS = 40.96

#: Windows with fewer packets than this are discarded by the paper.
MIN_PACKETS = 20

# --- Labels -----------------------------------------------------------------

#: Application (parsed from the capture file name) to the paper's category,
#: following Table VI of the paper. The released feature file uses these
#: category strings as its `labels` column.
APP_TO_CATEGORY = {
    "ssh": "C2",
    "rdp": "C2",
    "skype-chat": "CHAT",
    "sftp": "FILE_TRANSFER",
    "rsync": "FILE_TRANSFER",
    "scp": "FILE_TRANSFER",
    "netflix": "STREAMING",
    "vimeo": "STREAMING",
    "youtube": "STREAMING",
    "voip": "VOIP",
}

#: Display order for every table and chart that lists the classes.
CLASSES = ("C2", "CHAT", "FILE_TRANSFER", "STREAMING", "VOIP")

# --- Evaluation ---------------------------------------------------------------

#: Share of each class held out for test, as in the paper's 80/20 split.
TEST_FRACTION = 0.20

#: Repeated splits per protocol. The paper reports means over ten runs.
N_TRIALS = 10

#: The paper's headline micro-F1 on a random 80/20 window split
#: (Jorgensen et al. 2024, Section V-F: 0.982 +/- 0.004 over ten runs).
PAPER_MICRO_F1 = (0.982, 0.004)

#: Per-class recall read from the diagonal of the paper's Fig. 4 (average
#: confusion matrix over ten random 80/20 window splits). Read from a figure,
#: so precise to about +/-0.01.
PAPER_FIG4_RECALL = {
    "C2": 0.97,
    "CHAT": 0.99,
    "FILE_TRANSFER": 0.94,
    "STREAMING": 0.95,
    "VOIP": 1.00,
}

#: MLflow tracking store: a SQLite file local to the repo and gitignored
#: (ADR-0010, superseding ADR-0006's file store). Artifacts go to ./mlruns.
MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
