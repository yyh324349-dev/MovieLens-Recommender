# Sequential Movie Recommendation with Deep Learning

Repository: https://github.com/yyh324349-dev/MovieLens-Recommender

Deep-learning course group project: predict the movies a user will most likely
be interested in next, from their historical rating sequence (MovieLens
latest-small), and produce a Top-10 personalized recommendation list for every
user.

## Task

* **Input**: each user's chronologically ordered rating history (implicit feedback).
* **Output**: for every user, a ranked Top-10 list of never-interacted movies.
* **Metrics**
  * **AUC** — per-user area under the ROC curve, where the held-out test items
    are ranked against **all** of the user's never-interacted items (full
    candidate set, no negative subsampling).
  * **MAP@10 / NDCG@10** — computed on the Top-10 of the same full ranking
    (binary relevance).

## Models (all implemented in PyTorch)

| Model | File | Idea |
|---|---|---|
| **MLP** (NCF baseline) | `src/models.py` | user & item embeddings concatenated through an MLP classifier (point-wise BCE with sampled negatives) |
| **1D-CNN** | `src/models.py` | two Conv1d layers over the item-embedding sequence capture local interest patterns; global max-pooling |
| **GRU** | `src/models.py` | recurrent encoding of the rating sequence models long-term interest evolution |
| **SASRec-lite** | `src/models.py` | lightweight Transformer: causal self-attention over item + position embeddings (2 layers, 2 heads) |
| **GRU + Genre** *(bonus: side information)* | `src/models.py` | item representation = CF embedding + learned projection of the genre multi-hot vector |
| **GAN augmentation** *(bonus)* | `src/gan.py` | a profile GAN synthesises artificial user histories that augment MLP training; the effect on AUC / MAP@10 / NDCG@10 is measured |

## Project layout

```
├── run_all.py                  # end-to-end experiment runner (PyCharm: Run 'run_all')
├── MovieLens_Recommender.ipynb # self-contained notebook: data -> models -> results
├── src/
│   ├── config.py               # paths & hyper-parameters
│   ├── data_utils.py           # loading, id mapping, temporal split, negative sampling
│   ├── eda.py                  # exploratory data analysis figures
│   ├── models.py               # all recommender architectures
│   ├── train.py                # training loops (point-wise & next-item)
│   ├── evaluate.py             # full-set AUC / MAP@10 / NDCG@10 evaluation
│   ├── export_top10.py         # per-user Top-10 CSV export (deliverable)
│   ├── gan.py                  # bonus: GAN data augmentation
│   └── plots.py                # comparison figures
├── tools/                      # build_report.py, build_notebook.py, export_top10.py, make_ppt.py
├── results/                    # metrics.json, figures, top-10 files (generated)
├── ratings.csv movies.csv tags.csv
└── requirements.txt
```

## Getting started

```bash
pip install -r requirements.txt
python run_all.py          # full experiment suite (~1 h on CPU)
QUICK=1 python run_all.py  # 1-epoch smoke test
jupyter notebook MovieLens_Recommender.ipynb   # or open in PyCharm / VS Code
```

In PyCharm, open the project folder and simply run `run_all.py`; all modules
insert `src/` into `sys.path` themselves, so no interpreter settings are needed.

## Method details

* **Temporal split** — per user, ratings are sorted by timestamp: the last 3
  interactions are test positives, 1 interaction before them is used for
  per-epoch model selection (validation), the rest is training data.
* **Sequence models** train on next-item prediction (BCE, 1 sampled negative
  per step) over every position of every user's history, with the input
  window truncated to the 50 most recent interactions. Sequence models score
  candidates by tying the output layer to the item-embedding matrix. The
  Transformer scores by **cosine similarity** (both sides L2-normalised):
  with plain dot-product tying, the unbounded user vector and the item
  embeddings reinforce each other and the logit scale runs away; normalising
  bounds the scores to [-1, 1] and stabilises training immediately.
* **Evaluation protocol** — for each user the held-out test positives are
  ranked against every never-interacted movie; AUC is averaged over users, and
  MAP@10 / NDCG@10 are computed on the Top-10 cut of the same ranking.

## Results

Full-candidate-set evaluation (test positives ranked against ~9,500 unseen
movies per user, averaged over 610 users; leave-last-3-out protocol):

| Model | AUC | MAP@10 | NDCG@10 | Hit@10 | Median rank |
|---|---|---|---|---|---|
| MLP (NCF baseline) | 0.8558 | **0.0145** | **0.0264** | 0.0934 | 532 |
| 1D-CNN | 0.8303 | 0.0084 | 0.0170 | 0.0754 | 711 |
| GRU | 0.8386 | 0.0110 | 0.0211 | 0.0820 | 610 |
| SASRec-lite | 0.8477 | 0.0112 | 0.0234 | **0.1000** | 582 |
| GRU + Genre *(bonus)* | **0.8697** | 0.0142 | 0.0262 | 0.0951 | **460** |
| MLP + GAN augmentation *(bonus)* | 0.8659 | 0.0133 | 0.0247 | 0.0885 | 518 |

Take-aways: with strong negative sampling the static MLP baseline is very
competitive on head ranking (NDCG@10), while sequence / side-information models
win on whole-list ranking quality (AUC, median rank) and hit rate; genre fusion
is the most reliable improvement, and GAN augmentation gives a consistent AUC
gain. See the notebook and `results/metrics.json` for details.

### Per-user Top-10 deliverable

The assignment asks for a Top-10 list for **every** user, not only aggregate
metrics, so `results/top10_all_users.csv` contains 610 users x 10 ranked,
never-interacted movies each (columns `userId, rank, movieId, title, genres,
score, model`). It is produced with the best model by NDCG@10 (the MLP
baseline) and is written by `run_all.py` at the end of the pipeline; regenerate
it alone in ~2 minutes with

```bash
python tools/export_top10.py            # add --model gru-genre for the AUC winner
```

The same seed reproduces the reported metrics exactly (AUC 0.8558, MAP@10
0.0145, NDCG@10 0.0264), so the CSV matches the numbers in the report.


## Dataset citation

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
> History and Context. ACM Transactions on Interactive Intelligent Systems
> (TiiS) 5, 4: 1–19. <https://doi.org/10.1145/2827872>
