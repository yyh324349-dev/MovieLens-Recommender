# %% ------------------------------------------------------------------------
"""Build the submission notebook from the src/ modules.

The notebook embeds the actual code of every src module (split on the '# %%'
cell markers), interleaved with Chinese markdown explanations, so it is fully
self-contained while the .py modules remain the single source of truth.

Usage:
    python tools/build_notebook.py            # full notebook
    python tools/build_notebook.py --quick    # 1-epoch version (smoke test)
"""
import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "MovieLens_Recommender.ipynb"
OUT_QUICK = ROOT / "MovieLens_Recommender_quick.ipynb"

# 'from <local module> import ...' lines are stripped from embedded cells:
# the config cell already binds every constant into the notebook namespace,
# so later cells must NOT re-import them (it would defeat runtime overrides).
LOCAL_MODULES = r"(config|data_utils|models|train|evaluate|gan|eda|plots)"
LOCAL_IMPORT_PAREN = re.compile(rf"^from {LOCAL_MODULES} import \(.*?\)[ \t]*$",
                                re.M | re.S)          # multi-line, bracketed
LOCAL_IMPORT_LINE = re.compile(rf"^from {LOCAL_MODULES} import .*$", re.M)


# %% ------------------------------------------------------------------------
def parse_segments(path: Path):
    """Split a src file into code-cell bodies on the '# %%' markers."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    cells = []
    parts = text.split("\n# %%")
    for i, part in enumerate(parts):
        lines = part.split("\n")
        if i == 0 and lines[0].startswith("# %%"):
            lines = lines[1:]                      # drop the marker of part 0
        elif i > 0:
            lines = lines[1:]                      # drop the marker remainder
        body = LOCAL_IMPORT_PAREN.sub("", "\n".join(lines))
        body = LOCAL_IMPORT_LINE.sub("", body).strip("\n")
        if body.strip() and not body.lstrip().startswith("if __name__"):
            cells.append(body.strip())
    return cells


# %% ------------------------------------------------------------------------
def build(quick: bool):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                 "language": "python"}
    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text))

    def code(text):
        cells.append(nbf.v4.new_code_cell(text))

    # ------------------------------------------------------------------ title
    md("""# 基于用户评分序列的电影个性化推荐预测

**深度学习小组作业** —— MovieLens-Small 序列推荐

| 成员 | 分工 | 工作量占比 |
|---|---|---|
| 叶源桂(组长,121052024085) | 总体设计与进度管理;MLP 基线实现;README 与 GitHub 仓库;报告统稿 | 20% |
| 张启源(121052024080) | 数据预处理(时序划分、负采样)与探索性分析 | 16% |
| 许迅宁(121052024082) | 1D-CNN 与 GRU 模型实现与训练 | 16% |
| 李泽豪(121052024086) | SASRec-lite 实现与调参(余弦打分稳定性) | 16% |
| 叶淇(121052024081) | 评估体系(AUC / MAP@10 / NDCG@10)与结果可视化 | 16% |
| 周潇鹏(121052024079) | GAN 数据增强、题材融合加分实验与 Notebook 整理 | 16% |

**任务**:根据用户的历史电影评分序列,预测用户未来最可能感兴趣的电影,为每个用户生成 Top-10 个性化推荐列表。

**评价指标**:

* **AUC**:将每个用户留出的测试正样本与该用户**全部未交互电影**一起排序,计算 ROC 曲线下面积(全候选集,不做负采样),再对用户取平均;
* **MAP@10 / NDCG@10**:在上述全量排序的 Top-10 截断上,以测试正样本为相关文档计算,对用户取平均。

**实现说明**:本 Notebook 由 `src/` 目录下的模块代码自动组装而成,单元格代码与 `src/*.py` 完全一致,可直接 Restart & Run All 复现全部结果。""")

    # ------------------------------------------------------------- bootstrap
    code("""import sys
from pathlib import Path

# make the src/ modules importable regardless of the notebook's launch dir
sys.path.insert(0, str((Path.cwd() / "src").resolve()))

import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} | device: {device}")""")

    # ---------------------------------------------------------------- config
    md("""## 1. 全局配置

所有超参数集中在一个配置单元中:嵌入维度 64,序列窗口 50,批大小 128,Adam 学习率 1e-3。每个用户**按时间排序后**最后 3 条评分作为测试正样本,其前 1 条用于逐 epoch 模型选择,其余为训练数据。""")
    code("\n\n".join(parse_segments(SRC / "config.py")))
    if quick:
        code("""# quick smoke-test override (full notebook trains with the config values above)
NUM_EPOCHS_MLP = NUM_EPOCHS_SEQ = 1
GAN_EPOCHS = 20
GAN_SYNTH_USERS = 200""")

    # -------------------------------------------------------------- data prep
    md("""## 2. 数据加载与预处理:ID 重映射、时序划分与负采样

预处理要点:

1. **ID 重映射**:userId / movieId 映射为从 0 开始的连续整数索引;物品索引 0 保留给 `<pad>`,便于序列右填充;
2. **时序划分**:对每个用户按 timestamp 升序排列,切分出 train / val / test 三段(防止用未来数据预测过去,符合推荐系统真实场景);
3. **负采样池**:为每个用户维护"从未交互过的电影"池,训练时从中采样负样本,评估时作为候选集;
4. **序列样本**:序列模型的每个训练样本是"(最近交互历史 → 下一部电影)",截取最近 50 条作为窗口。""")
    code("\n\n".join(parse_segments(SRC / "data_utils.py")))

    # -------------------------------------------------------------------- eda
    md("""## 3. 数据加载与探索性分析(EDA)

数据集为 MovieLens latest-small:`ratings.csv`(核心,10 万条评分)、`movies.csv`(电影属性,选做)、`tags.csv`(用户标签,选做)。下面从评分分布、用户活跃度、物品流行度长尾、题材分布与时间跨度五个角度观察数据特征。""")
    code("\n\n".join(parse_segments(SRC / "eda.py")))
    code("""ratings, movies, tags = load_raw()
print(f"ratings {ratings.shape}, movies {movies.shape}, tags {tags.shape}")
ratings.head()""")
    code("""figs, eda_stats = run_eda(ratings, movies, save_dir=FIG_DIR)
for fig in figs.values():
    display(fig)
eda_stats""")

    # ------------------------------------------------------------- container
    md("""## 4. 构建统一数据容器

将 ID 映射、题材 multi-hot 矩阵、时序划分与负采样池整合进一个 `MovieData` 对象,后续模型训练与评估全部基于它。""")
    code("""data = MovieData(ratings, movies)
print(f"users: {data.num_users}, items: {data.num_items - 1} (+1 pad slot)")
print(f"train interactions: {data.n_train_interactions}")
print(f"test positives per user: {len(data.test_pos[0])}, "
      f"val positives: {sum(len(v) > 0 for v in data.val_pos)}")
print(f"rating matrix sparsity: {data.sparsity() * 100:.2f}%")
print(f"genres: {len(data.genre_names)} -> {data.genre_names}")""")

    # ----------------------------------------------------------------- models
    md("""## 5. 模型构建

实现 5 个模型(满足"不少于两种"的要求,并覆盖课程列出的全部备选结构):

| 模型 | 结构 | 选择原因 |
|---|---|---|
| **MLP**(NCF 基准) | 用户/物品嵌入拼接 → 两层 MLP → 二分类 | 最简单的深度协同过滤,作为对照基线,不含时序信息 |
| **1D-CNN** | 物品嵌入序列 → 两层 Conv1d(k=3) → 全局最大池化 | 卷积提取局部兴趣模式(相邻交互的组合偏好),计算高效 |
| **GRU** | 物品嵌入序列 → GRU → 最后时刻隐状态 | 门控循环捕捉长程时序依赖,建模兴趣演化 |
| **SASRec-lite** | 物品嵌入×√d + 位置嵌入 → 2 层因果自注意力 → 末位置隐状态 | 自注意力可直接建模任意距离的物品关联,是序列推荐的主流结构 |
| **GRU+Genre**(加分) | 物品表示 = CF 嵌入 + 题材 multi-hot 的线性投影 | 引入 movies.csv 侧信息的特征融合,验证多特征融合的收益 |

序列模型统一采用**输出层与物品嵌入矩阵绑定的内积打分**(SASRec 做法):编码出用户向量 h 后,对所有候选物品一次矩阵乘法即可完成全量打分。""")
    code("\n\n".join(parse_segments(SRC / "models.py")))

    # --------------------------------------------------------- train & eval
    md("""## 6. 训练与评估协议

**训练**

* MLP:逐点二分类,每个正样本配 4 个采样的未交互负样本,BCEWithLogitsLoss;
* 序列模型(CNN/GRU/SASRec):下一物品预测,每个历史位置预测真实下一物品(标签 1)对 1 个采样负样本(标签 0),同样用 BCE;每个 epoch 结束在验证集上计算 AUC,**保留验证 AUC 最高的 epoch 权重**(early model selection)。

**评估**(完整流程见 `evaluate.py`)

* 候选集 = 该用户留出的测试正样本 ∪ 全部未交互电影(约 9500 部/用户,全候选集无采样偏差);
* 指标:AUC(逐用户 roc_auc_score 取平均)、AP@10 → MAP@10、NDCG@10(二值相关,折损 1/log2(r+1))、Hit@10。""")
    code("\n\n".join(parse_segments(SRC / "evaluate.py")))
    code("\n\n".join(parse_segments(SRC / "train.py")))

    # ----------------------------------------------------------- experiments
    def experiment(name, var, ctor, kind, tkwargs=""):
        md(f"### 实验:{name}\n\n训练并在全候选集上评估。")
        call_args = f"{var}, data, device=device{', ' + tkwargs if tkwargs else ''}"
        body = [f"results, trained = {{}}, {{}}" if var == "mlp" else "# (results/trained 已在上一单元初始化)",
                "set_seed()",
                "t0 = time.time()",
                f"{var} = {ctor}.to(device)",
                f"history_{var} = train_{kind}({call_args})",
                f"trained[{name!r}] = {var}",
                f"results[{name!r}] = evaluate_model({var}, data, device=device)",
                f"results[{name!r}]['train_time_s'] = round(time.time() - t0, 1)",
                f"results[{name!r}]['loss_curve'] = history_{var} if isinstance(history_{var}, list) else history_{var}['loss']",
                f"results[{name!r}]"]
        code("\n".join(body))

    md("## 7. 实验一:MLP(NCF 基线)")
    experiment("MLP", "mlp", "MLPRecommender(data.num_users, data.num_items)", "mlp")
    md("## 8. 实验二:1D-CNN")
    experiment("1D-CNN", "cnn", "CNNRecommender(data.num_items)", "seq")
    md("## 9. 实验三:GRU")
    experiment("GRU", "gru", "GRURecommender(data.num_items)", "seq")
    md("""## 10. 实验四:SASRec-lite(轻量 Transformer)

实现细节:物品嵌入乘以 √d 并加入可学习位置嵌入,2 层因果自注意力(norm-first),取最后一个有效位置的隐状态作为用户向量。**打分采用余弦相似度**——用户向量与物品嵌入打分前各自做 L2 归一化。这是因为输出层与物品嵌入矩阵绑定时,无界的用户向量 h 会与正样本嵌入互相拉近形成正反馈、导致 logit 尺度发散(实验中曾出现 BCE>24 的发散现象);归一化把分数限制在 [-1,1],模型只能靠"方向"区分物品,训练立刻稳定。""")
    experiment("SASRec-lite", "sas", "TransformerRecommender(data.num_items)", "seq")
    md("""## 11. 实验五(加分):GRU + 题材特征融合

物品表示变为 `item_emb + genre_proj(genre multi-hot)`,题材投影层零初始化,训练从纯协同过滤状态平滑过渡,验证 movies.csv 侧信息带来的增益。""")
    experiment("GRU+Genre", "gru_g", "GRUGenreRecommender(data.num_items, data.genre_matrix)", "seq")

    # ------------------------------------------------------------------- gan
    md("""## 12. 加分实验:GAN 合成用户序列用于数据增强

**设计**:

1. 把每个真实用户表示成全目录 multi-hot "偏好画像"向量;
2. **生成器**:噪声 z → 用户兴趣向量 u → 与(冻结的、由 GRU 预训练的)物品嵌入矩阵内积 → sigmoid 得到全目录偏好分布——生成器的打分方式与推荐模型完全同构,保证合成画像落在推荐模型可用的流形上;可学习的 scale/bias 用于校准生成密度;
3. **判别器**:MLP 判别画像来自真实用户还是生成器;
4. **合成用户**:取生成画像中概率最高的 top-k 部电影作为该"合成用户"的历史序列(k 从真实用户历史长度分布中抽取),将其作为额外正样本加入 MLP 训练集,对比增强前后的 AUC / MAP@10 / NDCG@10。""")
    code("\n\n".join(parse_segments(SRC / "gan.py")))
    code("""set_seed()
t0 = time.time()
G = train_gan(data, device=device,
              item_emb_weight=trained["GRU"].item_emb.weight[1:])
extra_pairs = generate_synthetic(G, data)
print(f"generated {GAN_SYNTH_USERS} synthetic users -> "
      f"{len(extra_pairs)} extra interactions ({time.time() - t0:.0f}s)")

set_seed()
t0 = time.time()
mlp_gan = MLPRecommender(data.num_users + GAN_SYNTH_USERS, data.num_items).to(device)
history_mlp_gan = train_mlp(mlp_gan, data, device=device, extra_pairs=extra_pairs)
trained["MLP+GAN"] = mlp_gan
results["MLP+GAN"] = evaluate_model(mlp_gan, data, device=device)
results["MLP+GAN"]["train_time_s"] = round(time.time() - t0, 1)
results["MLP+GAN"]["loss_curve"] = history_mlp_gan
results["MLP+GAN"]""")

    # --------------------------------------------------------------- summary
    md("## 13. 结果汇总与对比")
    code("\n\n".join(parse_segments(SRC / "plots.py")))
    code("""rows = {}
for name, m in results.items():
    rows[name] = {"AUC": round(m["AUC"], 4),
                  f"MAP@{AT_K}": round(m[f"MAP@{AT_K}"], 4),
                  f"NDCG@{AT_K}": round(m[f"NDCG@{AT_K}"], 4),
                  f"Hit@{AT_K}": round(m[f"Hit@{AT_K}"], 4),
                  "median_rank": round(m.get("median_rank", float("nan"))),
                  "train(s)": m.get("train_time_s")}
summary_df = pd.DataFrame(rows).T
summary_df""")
    code("""RESULTS_DIR.mkdir(exist_ok=True)
(RESULTS_DIR / "metrics.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False, default=float),
    encoding="utf-8")

fig = plot_loss_curves(results)
fig.savefig(FIG_DIR / "loss_curves.png", dpi=150)
display(fig)
fig = plot_metric_bars(results)
fig.savefig(FIG_DIR / "metric_bars.png", dpi=150)
display(fig)""")

    # ------------------------------------------------------------------ top10
    md("""## 14. Top-10 推荐列表示例

用 NDCG@10 最优的模型为示例用户生成 Top-10 推荐,并与该用户最近的观影历史对照,直观检验推荐的合理性。""")
    code("""best = max(results, key=lambda n: results[n]["NDCG@10"])
print(f"Best model by NDCG@10: {best}\\n")

print(f"User {data.idx2user[0]} recent history:")
for iid in data.train_seqs[0][-5:]:
    print("  -", data.title_of.get(int(data.idx2item[iid]), "?"))

print("\\nTop-10 recommendations:")
for rank, (iid, score) in enumerate(recommend_top10(trained[best], data, u=0), 1):
    print(f"{rank:2d}. {data.title_of.get(int(data.idx2item[iid]), '?')} "
          f"(score {score:.4f})")""")

    # ------------------------------------------------------------ conclusion
    md("""## 15. 结论与改进方向

**(结论要点由下面单元根据实际结果自动输出)**

* 对比 ID-based 基线(MLP)与序列模型(CNN/GRU/SASRec)的差距,验证时序建模的价值;
* 观察题材融合与 GAN 数据增强两个加分实验带来的增益;
* 可能的改进方向:更大序列窗口与更长训练、负采样策略(流行度负采样/共享负样本)、rerank 特征(流行度、时效性)、候选集采样的快速评估、更完整的 SASRec 结构等。""")
    code("""best_auc = max(results, key=lambda n: results[n]["AUC"])
best_ndcg = max(results, key=lambda n: results[n]["NDCG@10"])
print(f"AUC 最优模型:      {best_auc:<10} {results[best_auc]['AUC']:.4f}")
print(f"NDCG@10 最优模型:  {best_ndcg:<10} {results[best_ndcg]['NDCG@10']:.4f}")
print()
g1, g2 = results["GRU"], results["GRU+Genre"]
print(f"题材融合(加分):  AUC {g1['AUC']:.4f} -> {g2['AUC']:.4f} | "
      f"NDCG@10 {g1['NDCG@10']:.4f} -> {g2['NDCG@10']:.4f}")
b1, b2 = results["MLP"], results["MLP+GAN"]
print(f"GAN 数据增强(加分): AUC {b1['AUC']:.4f} -> {b2['AUC']:.4f} | "
      f"NDCG@10 {b1['NDCG@10']:.4f} -> {b2['NDCG@10']:.4f}")""")

    md("""## 参考

1. Harper & Konstan (2015). *The MovieLens Datasets: History and Context.* TiiS.
2. He et al. (2017). *Neural Collaborative Filtering.* WWW.
3. Kang & McAuley (2018). *Self-Attentive Sequential Recommendation (SASRec).* ICDM.
4. Goodfellow et al. (2014). *Generative Adversarial Nets.* NeurIPS.""")
    nb.cells = cells
    return nb


# %% ------------------------------------------------------------------------
if __name__ == "__main__":
    if "--quick" in sys.argv:
        nbf.write(build(quick=True), OUT_QUICK)
        print(f"wrote {OUT_QUICK}")
    else:
        nbf.write(build(quick=False), OUT)
        print(f"wrote {OUT}")
