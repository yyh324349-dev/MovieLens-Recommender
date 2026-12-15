# %% ------------------------------------------------------------------------
"""Global configuration: paths, hyper-parameters and experiment defaults."""
from pathlib import Path

try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:                    # executed as a notebook cell (no __file__)
    PROJECT_ROOT = Path.cwd()
DATA_DIR = PROJECT_ROOT          # the three csv files live in the project root
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figs"

SEED = 42

# --- model / training hyper-parameters --------------------------------------
EMB_DIM = 64            # embedding dimension for users and items
MAX_SEQ_LEN = 50        # recent-history window fed to sequence models
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-6
NUM_EPOCHS_MLP = 6      # MLP sees 5 pairs per interaction (1 pos + 4 neg) -> fewer epochs
NUM_EPOCHS_SEQ = 12     # epochs for CNN / GRU / SASRec-style models
NEG_PER_POS_MLP = 4     # negatives sampled per positive pair (MLP)
NEG_PER_POS_SEQ = 1     # negatives sampled per next-item step (CNN / GRU / Transformer)
DROPOUT = 0.3
NUM_LAYERS_SASREC = 2
NUM_HEADS_SASREC = 2

# --- evaluation protocol -----------------------------------------------------
N_TEST = 3              # last-N interactions per user held out as test positives
N_VAL = 1               # one interaction before the test window, used for model selection
AT_K = 10               # cutoff for MAP@10 / NDCG@10

# --- bonus: GAN data augmentation --------------------------------------------
GAN_NOISE_DIM = 64
GAN_EPOCHS = 300
GAN_SYNTH_USERS = 400   # number of synthetic users generated for augmentation
