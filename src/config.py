from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
for folder in [DATA, FIG, TAB]:
    folder.mkdir(parents=True, exist_ok=True)

CUTOFF = 60          # prediction day
MARKING_DAYS = 14    # assumed time needed to mark work
SEED = 42            # fixed random seed
KEY = ["code_module", "code_presentation", "id_student"]

NUM = ["num_of_prev_attempts", "studied_credits", "date_registration",
       "total_clicks", "active_days", "materials_used", "days_since_active",
       "forum_clicks", "quiz_clicks", "content_clicks", "due_count",
       "submitted_count", "missing_count", "avg_score", "has_score"]
CAT = ["code_module", "highest_education", "age_band"]

def save_plot(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=200)
    plt.show()