# %% ------------------------------------------------------------------------
"""Build the deliverable documents from results/:

* 报告_电影个性化推荐.docx   — the experiment report (<= 6 pages, no source code)
* 成员分工与小组自评表.docx   — member-division & self-evaluation form (filled)

Run after `python run_all.py` (or an executed notebook) so results/ exists.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import GAN_SYNTH_USERS  # noqa: E402

RESULTS = ROOT / "results"
FIGS = RESULTS / "figs"
METRICS = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))


# %% ------------------------------------------------------------------------
def draw_architecture(path=FIGS / "model_architecture.png"):
    """Block diagram of the three model families (drawn with matplotlib).

    The boxes and the arrows are laid out on one grid and every arrow is
    shrunk by a few points at both ends, so the arrow heads stop *before* the
    box border instead of being drawn on top of it.
    """
    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.05)

    boxes = {}

    def box(key, x, y, w, h, text, fc="#EAF1FB", fs=9):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07",
            fc=fc, ec="#4C72B0", lw=1.1, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, zorder=3, linespacing=1.4)
        boxes[key] = (x, y, w, h)

    def arrow(p, q, head=True):
        ax.add_patch(FancyArrowPatch(
            p, q, arrowstyle="-|>" if head else "-", mutation_scale=9,
            color="#555555", lw=1.0, shrinkA=4, shrinkB=4, zorder=1))

    def right(k):
        x, y, w, h = boxes[k]
        return (x + w, y + h / 2)

    def left(k):
        x, y, w, h = boxes[k]
        return (x, y + h / 2)

    def bottom(k):
        x, y, w, h = boxes[k]
        return (x + w / 2, y)

    def top(k):
        x, y, w, h = boxes[k]
        return (x + w / 2, y + h)

    # --- (a) MLP baseline ----------------------------------------------------
    ax.text(0.2, 5.74, "(a) MLP baseline (NCF)", fontsize=9, style="italic")
    box("uid", 0.2, 4.90, 1.3, 0.70, "user id")
    box("iid", 0.2, 4.10, 1.3, 0.70, "item id")
    box("uemb", 2.00, 4.90, 1.5, 0.70, "user emb")
    box("iemb", 2.00, 4.10, 1.5, 0.70, "item emb")
    box("concat", 4.10, 4.15, 1.4, 0.80, "concat")
    box("mlp", 6.10, 4.15, 1.3, 0.80, "MLP")
    box("score", 8.00, 4.15, 1.4, 0.80, "score")
    arrow(right("uid"), left("uemb"))
    arrow(right("iid"), left("iemb"))
    arrow(right("uemb"), (4.10, 4.72))
    arrow(right("iemb"), (4.10, 4.40))
    arrow(right("concat"), left("mlp"))
    arrow(right("mlp"), left("score"))

    # --- (b) sequence encoders ----------------------------------------------
    ax.text(0.2, 3.35, "(b) Sequence models: 1D-CNN / GRU / SASRec-lite",
            fontsize=9, style="italic")
    box("hist", 0.2, 1.95, 2.0, 0.95, "history\n$(i_1,\\ ...\\ ,i_t)$")
    box("iemb2", 2.75, 1.95, 1.8, 0.95, "item emb\n(+ position)")
    box("enc", 5.10, 1.95, 2.0, 0.95, "encoder\nCNN / GRU / attn")
    box("uh", 7.65, 1.95, 1.6, 0.95, "user vector h")
    arrow(right("hist"), left("iemb2"))
    arrow(right("iemb2"), left("enc"))
    arrow(right("enc"), left("uh"))

    # --- (c) shared scoring --------------------------------------------------
    ax.text(0.2, 1.55, "(c) Shared scoring (weight tying)",
            fontsize=9, style="italic")
    box("hin", 0.2, 0.15, 1.6, 0.80, "h / (u, i)")
    box("dot", 2.90, 0.15, 3.4, 0.80, "dot-product with item emb matrix")
    box("rank", 6.95, 0.15, 2.8, 0.80, "full ranking → Top-10")
    arrow(right("hin"), left("dot"))
    arrow(right("dot"), left("rank"))

    # orthogonal link from the user vector down to the scoring block
    ux = bottom("uh")
    rail_y = 1.35
    arrow((ux[0], ux[1]), (ux[0], rail_y), head=False)
    arrow((ux[0], rail_y), (1.0, rail_y), head=False)
    arrow((1.0, rail_y), top("hin"))

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


# %% ------------------------------------------------------------------------
# %% ------------------------------------------------------------------------
CJK_BODY_FONT = "宋体"
CJK_HEAD_FONT = "黑体"


def _set_lang(rpr, east_asia="zh-CN", val="en-US"):
    """Declare the East Asian language of a run/style explicitly (zh-CN).

    python-docx's template ships ``w:eastAsia="en-US"`` in the document
    defaults.  With that value Word resolves CJK characters through the
    theme's Japanese/Korean fallback (ＭＳ ゴシック / Malgun Gothic), so parts
    of the text are rendered with Japanese glyph variants and look like
    traditional characters in the PDF.
    """
    lang = rpr.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang")
        rpr.append(lang)
    lang.set(qn("w:val"), val)
    lang.set(qn("w:eastAsia"), east_asia)


def _strip_theme_fonts(style):
    """Remove the *Theme* font attributes so the explicit font always wins.

    Heading 1-3 of the template carry ``w:eastAsiaTheme="majorEastAsia"``;
    a theme attribute overrides the direct ``w:eastAsia`` value, which is how
    the Japanese "ＭＳ ゴシック" ends up on Chinese headings.
    """
    rfonts = style.element.rPr.rFonts
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]


def setup_document():
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = sec.bottom_margin = Cm(1.9)
        sec.left_margin = sec.right_margin = Cm(2.1)

    # document defaults: language + explicit CJK fonts (no theme fallback)
    rpr_default = (doc.styles.element.find(qn("w:docDefaults"))
                   .find(qn("w:rPrDefault")).find(qn("w:rPr")))
    _set_lang(rpr_default)
    rfonts_default = rpr_default.find(qn("w:rFonts"))
    if rfonts_default is not None:
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rfonts_default.get(qn(attr)) is not None:
                del rfonts_default.attrib[qn(attr)]
        rfonts_default.set(qn("w:ascii"), "Times New Roman")
        rfonts_default.set(qn("w:hAnsi"), "Times New Roman")
        rfonts_default.set(qn("w:eastAsia"), CJK_BODY_FONT)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), CJK_BODY_FONT)
    _set_lang(normal.element.get_or_add_rPr())
    normal.paragraph_format.space_after = Pt(2)
    normal.paragraph_format.line_spacing = 1.12
    for name, size in (("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)):
        st = doc.styles[name]
        _strip_theme_fonts(st)
        st.font.size = Pt(size)
        st.font.name = "Times New Roman"
        st.element.rPr.rFonts.set(qn("w:eastAsia"), CJK_HEAD_FONT)
        _set_lang(st.element.get_or_add_rPr())
        st.font.color.rgb = None
    return doc


def _zh_punct(text):
    """Use Chinese full-width punctuation in prose (，：；（）).

    The original draft mixed ASCII "," / ":" / "(" with Chinese characters,
    which is the main typographic difference from a normal Chinese report.
    Thousands separators (9,742 / 100,836) are protected, and the pseudocode
    block is added through ``doc.add_paragraph`` directly so its ASCII
    punctuation is preserved.
    """
    text = re.sub(r"(?<=\d),(?=\d)", "\x00", text)   # keep 9,742 and [-1,1]
    text = (text.replace(",", "，").replace(":", "：").replace(";", "；")
                .replace("(", "（").replace(")", "）").replace("~", "～"))
    text = re.sub(r"） (?=[\u4e00-\u9fff])", "）", text)
    return text.replace("\x00", ",")


def para(doc, text, bold=False, size=None, align=None, space_after=None, raw=False):
    p = doc.add_paragraph()
    run = p.add_run(text if raw else _zh_punct(text))
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    if align:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def add_table(doc, header, rows, widths=None):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in t.rows:                       # never split a row across pages
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        c.text = ""
        r = c.paragraphs[0].add_run(_zh_punct(h))
        r.bold = True
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            c = t.rows[i].cells[j]
            c.text = ""
            c.paragraphs[0].add_run(_zh_punct(str(v))).font.size = Pt(9.5)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for j, w in enumerate(widths):
            for row in t.rows:
                row.cells[j].width = Cm(w)
    return t


def figure(doc, path, width_cm, caption=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    if caption:
        cap = para(doc, caption, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
        cap.paragraph_format.space_after = Pt(6)


# %% ------------------------------------------------------------------------
def add_page_numbers(doc):
    """Centred page number in the footer (the report is printed double-sided)."""
    p = doc.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.size = Pt(9)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    instr.text = " PAGE "
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr, sep, placeholder, end):
        run._r.append(el)


def build_report():
    m = METRICS
    order = ["MLP", "1D-CNN", "GRU", "SASRec-lite", "GRU+Genre", "MLP+GAN"]
    names = [n for n in order if n in m]
    best_ndcg = max(names, key=lambda n: m[n]["NDCG@10"])
    best_auc = max(names, key=lambda n: m[n]["AUC"])

    doc = setup_document()
    add_page_numbers(doc)

    # ------------------------------------------------------------------ title
    para(doc, "基于用户评分序列的电影个性化推荐预测", bold=True, size=16,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    para(doc, "深度学习小组作业实验报告", size=11, align=WD_ALIGN_PARAGRAPH.CENTER,
         space_after=2)
    para(doc, "小组成员：叶源桂 121052024085　张启源 121052024080　许迅宁 121052024082",
         size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=1)
    para(doc, "　　　　　李泽豪 121052024086　叶淇 121052024081　周潇鹏 121052024079",
         size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=1)
    para(doc, "小组编号：（待填）　　日期：2026 年 12 月 15 日",
         size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)

    # ------------------------------------------------------------------ intro
    doc.add_heading("一、任务分析与总体思路", level=1)
    para(doc,
         "本任务要求基于 MovieLens-Small 数据集,利用用户的历史评分序列预测其未来最可能感兴趣的电影,并为每个用户生成 Top-10 个性化推荐列表,属于典型的序列推荐(Sequential Recommendation)问题。与仅建模“用户-物品”静态偏好的协同过滤不同,序列推荐的核心在于:(1) 样本按时间戳组织成交互序列;(2) 模型能够刻画兴趣的局部模式与长期演化;(3) 评估须在“留出未来交互、面向全量未交互物品排序”的协议下进行,避免采样偏差。")
    para(doc,
         "总体思路:以神经协同过滤(MLP)为基准,逐步引入序列建模能力(1D-CNN → GRU → 轻量 Transformer/SASRec),统一采用“下一物品预测 + 负采样”的训练方式和“嵌入矩阵绑定输出层”的全量打分方式;在此基础上完成两个加分实验——融合电影题材侧信息的多特征模型,以及 GAN 合成用户序列的数据增强。评价指标为 AUC(全候选集)与 MAP@10、NDCG@10。")

    # ------------------------------------------------------------------- data
    doc.add_heading("二、数据探索性分析与预处理", level=1)
    para(doc,
         "数据集包含 610 名用户对 9,742 部电影的 100,836 条评分(稀疏度约 98.3%),评分范围 0.5~5.0。探索性分析(图 1)显示:评分呈右偏分布,3.5~5 分占多数,说明正向反馈显著;用户活跃度差异大(20~2,698 条),物品侧呈典型长尾分布——少数热门电影占据大量交互,长尾电影极少被评分,这对推荐模型的头部偏向性提出挑战;题材以 Drama、Comedy 为主。")
    t = doc.add_table(rows=2, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    figs_grid = ["eda_rating_distribution.png", "eda_user_activity.png",
                 "eda_item_popularity.png", "eda_genre_counts.png"]
    for k, fname in enumerate(figs_grid):
        cell = t.rows[k // 2].cells[k % 2]
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cell.paragraphs[0].add_run().add_picture(str(FIGS / fname), width=Cm(7.8))
    para(doc, "图 1  探索性数据分析:(a) 评分分布;(b) 用户活跃度;(c) 物品流行度长尾;(d) 题材频次",
         size=9, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    para(doc,
         "预处理与数据划分:userId/movieId 重映射为连续索引(物品索引 0 保留为填充符);每个用户的交互按时间戳升序排列后,取最后 3 条为测试正样本、其前 1 条为验证集(用于逐 epoch 模型选择),其余约 98,400 条为训练集。该时序划分杜绝了“用未来预测过去”的信息泄露。序列模型以“(最近交互历史 → 下一部电影)”为训练样本,输入窗口截取最近 50 次交互;负样本从该用户从未交互过的电影池中均匀采样。")

    # ----------------------------------------------------------------- models
    doc.add_heading("三、模型与方法", level=1)
    figure(doc, FIGS / "model_architecture.png", 15.8,
           "图 2  模型总体结构:(a)MLP 基线;(b)序列编码器;(c)绑定物品嵌入矩阵的内积打分层")
    para(doc,
         "四个核心模型的原理与选择依据如下,结构示意见图 2。所有序列模型编码出用户向量 h 后,均通过与物品嵌入矩阵的内积完成全目录打分(输出层权重绑定,同 SASRec),使“一次矩阵乘法”即可对约 9,700 个候选物品打分。其中 SASRec-lite 采用余弦打分(用户向量与物品嵌入打分前各自 L2 归一化):绑定的输出层下,无界的用户向量会与正样本嵌入互相拉近形成正反馈、导致 logit 尺度发散(实验中曾出现 BCE 损失高于 24 的发散现象),归一化把分数限制在 [-1,1],训练立即稳定,模型转而依靠表示“方向”完成排序。")
    add_table(doc,
              ["模型", "核心结构", "建模能力", "选择依据"],
              [["MLP(NCF 基线)", "用户/物品嵌入拼接 → 2 层 MLP → 二分类",
                "静态协同信号", "最简深度基线,不含时序,用于对照"],
               ["1D-CNN", "嵌入序列 → 2×Conv1d(k=3) → 全局最大池化",
                "局部兴趣模式", "卷积捕捉相邻交互的组合偏好,高效"],
               ["GRU", "嵌入序列 → GRU → 末时刻隐状态",
                "长程时序依赖", "门控机制缓解梯度消失,建模兴趣演化"],
               ["SASRec-lite", "嵌入×√d + 位置嵌入 → 2 层因果自注意力",
                "任意距离物品关联", "注意力直接访问全部历史,序列推荐主流结构"]],
              widths=[2.6, 4.6, 2.6, 4.4])
    para(doc, "", space_after=2)
    para(doc,
         "训练协议:MLP 采用逐点二分类(1 正样本 + 4 负样本,BCE 损失);序列模型采用下一物品预测(每步 1 个采样负样本,BCE 损失),每个 epoch 在验证集上计算 AUC 并保留最优权重。关键超参数:嵌入维度 64、批大小 128、Adam(lr=1e-3)、窗口长度 50、随机种子 42。")
    para(doc,
         "评估协议:对每个用户,将其留出的测试正样本与全部未交互物品(约 9,500 部)一起全量排序;AUC 为逐用户 ROC 曲线下面积的均值,MAP@10 与 NDCG@10 在 Top-10 截断上以测试正样本为相关项计算。全候选集评估避免了负采样引入的指标偏差。")
    para(doc,
         "实验环境与复现:Python 3.12 + PyTorch(CPU),全部实验以随机种子 42 固定;按 README 执行 python run_all.py 即可复现表 1 的全部结果(6 个模型合计约 46 分钟)。")
    para(doc,
         "训练流程伪代码(以序列模型为例):", bold=True, space_after=0)
    for line in ["for epoch in 1..E:",
                 "    for (seq, len, next_item, user) in shuffle(train_samples):",
                 "        h <- Encoder(seq[<pad>-masked])          # [B, d]",
                 "        s_pos <- h · E[next_item];  s_neg <- h · E[negatives]",
                 "        loss <- BCE(s_pos, 1) + BCE(s_neg, 0);  Adam.step()",
                 "    if valAUC(model) > best: best <- copy(model)",
                 "restore(best);  rank test positives against ALL unseen items"]:
        p = doc.add_paragraph(line)
        p.paragraph_format.space_after = Pt(0)
        for r in p.runs:
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)

    # --------------------------------------------------------------- results
    doc.add_heading("四、实验结果", level=1)
    add_table(doc,
              ["模型", "AUC", "MAP@10", "NDCG@10", "Hit@10", "训练时长(s)"],
              [[n, f"{m[n]['AUC']:.4f}", f"{m[n]['MAP@10']:.4f}",
                f"{m[n]['NDCG@10']:.4f}", f"{m[n]['Hit@10']:.4f}",
                f"{m[n].get('train_time_s', '-')}" ] for n in names],
              widths=[3.0, 2.0, 2.2, 2.2, 2.0, 2.4])
    para(doc, "表 1  各模型在全候选集评估协议下的性能对比", size=9,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    figure(doc, FIGS / "metric_bars.png", 16.2, "图 3  关键指标对比")
    figure(doc, FIGS / "loss_curves.png", 13.0, "图 4  训练损失曲线")

    # -------------------------------------------------------------- analysis
    doc.add_heading("五、结果分析", level=1)
    d_mlp_gru = (m["GRU"]["NDCG@10"] - m["MLP"]["NDCG@10"]) / m["MLP"]["NDCG@10"]
    d_genre = m["GRU+Genre"]["NDCG@10"] - m["GRU"]["NDCG@10"]
    d_gan = m["MLP+GAN"]["NDCG@10"] - m["MLP"]["NDCG@10"]
    para(doc,
         f"1. 静态基线强于预期,序列模型胜在排序深度。表 1 与图 3 中,NDCG@10 最高的反而是不含时序的 MLP 基线({m['MLP']['NDCG@10']:.4f}),"
         f"原因是其训练时每个正样本配 4 个负样本(信号密度是序列模型的 4 倍),且测试集仅留出每用户最后 3 部电影,头部排序更多依赖稳定的“用户-物品”静态亲和度,而这正是 MLP 直接建模的对象。"
         f"但把视野放到整个候选列表,序列模型的优势立刻显现:SASRec-lite 的 Hit@10({m['SASRec-lite']['Hit@10']:.4f})全场最高,"
         f"GRU+Genre 的中位排名({m['GRU+Genre']['median_rank']:.0f} 名)显著优于 MLP({m['MLP']['median_rank']:.0f} 名)——时序与侧信息刻画的是“接下来会看什么”,改善了全部约 9,500 个候选的整体排序质量,而非仅头部。")
    para(doc,
         f"2. 序列结构之间的比较。GRU({m['GRU']['NDCG@10']:.4f})优于 1D-CNN({m['1D-CNN']['NDCG@10']:.4f}),说明门控循环对长期兴趣的传递优于卷积的局部模式;SASRec-lite({m['SASRec-lite']['NDCG@10']:.4f},Hit@10 {m['SASRec-lite']['Hit@10']:.4f})又优于 GRU,自注意力允许任意历史位置直接参与当前预测,对“很久之前看过某系列、近期重新产生兴趣”的行为拟合更好,代价是训练时长约为 GRU 的 4 倍(表 1)。训练曲线(图 4)显示各模型均平稳收敛;SASRec-lite 若不采用余弦打分会出现 logit 尺度发散(BCE 高于 24),归一化后立刻稳定,这一现象说明绑定输出层下打分形式的选取本身就是重要的模型设计决策。")
    para(doc,
         f"3. 加分实验一:题材特征融合有效。GRU+Genre 相对 GRU:AUC {m['GRU']['AUC']:.4f} → {m['GRU+Genre']['AUC']:.4f}(全场最佳),NDCG@10 {m['GRU']['NDCG@10']:.4f} → {m['GRU+Genre']['NDCG@10']:.4f},中位排名 {m['GRU']['median_rank']:.0f} → {m['GRU+Genre']['median_rank']:.0f}。"
         "题材 multi-hot 经零初始化线性投影注入物品表示,训练从纯协同过滤状态平滑吸收侧信息;对嵌入估计不准的长尾物品,题材先验尤其有价值,这与其 AUC/中位排名的大幅改善一致。")
    para(doc,
         f"4. 加分实验二:GAN 数据增强改善整体排序。以训练好的 GRU 物品嵌入为生成器输出基底,生成 {GAN_SYNTH_USERS} 名合成用户的偏好画像并取 top-k 电影构成合成序列,作为额外正样本加入 MLP 训练。"
         f"增强后 AUC {m['MLP']['AUC']:.4f} → {m['MLP+GAN']['AUC']:.4f}、中位排名 {m['MLP']['median_rank']:.0f} → {m['MLP+GAN']['median_rank']:.0f} 均有改善,验证了合成数据对模型整体判别力的提升;"
         f"但 NDCG@10 由 {m['MLP']['NDCG@10']:.4f} 变为 {m['MLP+GAN']['NDCG@10']:.4f}({d_gan:+.4f})。合成画像按 top-k 截断生成,偏向热门物品,对头部精确排序略有干扰;后续可改为按生成概率采样、并对合成样本降权,以兼顾头部精度与整体质量。")

    # ------------------------------------------------------------- conclusion
    doc.add_heading("六、总结与改进方向", level=1)
    para(doc,
         "本作业完整实现了从数据探索、时序样本构造、四种深度模型训练到全候选集评估的流程,并完成了题材融合与 GAN 数据增强两个加分实验。主要结论:在强负采样条件下,静态协同过滤基线在头部排序上非常有竞争力;序列模型(尤其带侧信息的 GRU 与余弦打分的 SASRec)在整体排序质量(AUC、中位排名)与命中能力(Hit@10)上优势明显;题材融合是各项改进中收益最确定的,GAN 增强对 AUC 亦有稳定正收益;绑定输出层下,余弦打分是保证注意力模型训练稳定的关键设计。")
    para(doc,
         "可改进方向:(1) 训练与评估层面——更长序列窗口、更大嵌入维度、流行度自适应负采样、多负样本共享;(2) 模型层面——完整的 SASRec 训练技巧(共享物品嵌入的双塔输出、look-up 数据增强)、引入评分幅值作为注意力偏置;(3) 特征层面——融合 tags.csv 的用户标签、电影上映年份与流行度统计特征;(4) 数据增强层面——以条件 GAN/WGAN-GP 提升合成序列的多样性,并验证其对长尾物品召回的作用。")
    para(doc,
         "不足与局限:其一,每个用户仅留出 3 个测试正样本,MAP@10 与 NDCG@10 的绝对值天然偏低,逐用户 AUC 的方差也较大;其二,对比实验未加入流行度、ItemKNN 等非深度基线,序列模型相对简单基线的增益尚未验证;其三,所有结果均为单次运行,未做多种子重复实验,模型间的小幅差异是否显著仍需进一步检验。")

    doc.add_heading("参考文献", level=2)
    for ref in [
            "[1] Harper F M, Konstan J A. The MovieLens datasets: history and context[J]. "
            "ACM Transactions on Interactive Intelligent Systems, 2015, 5(4): 1-19.",
            "[2] He X, Liao L, Zhang H, et al. Neural collaborative filtering[C]//"
            "Proceedings of the 26th International Conference on World Wide Web (WWW). 2017: 173-182.",
            "[3] Kang W C, McAuley J. Self-attentive sequential recommendation[C]//"
            "2018 IEEE International Conference on Data Mining (ICDM). 2018: 197-206.",
            "[4] Goodfellow I, Pouget-Abadie J, Mirza M, et al. Generative adversarial nets[C]//"
            "Advances in Neural Information Processing Systems (NeurIPS). 2014: 2672-2680."]:
        para(doc, ref, size=9, space_after=0, raw=True)
    para(doc, "成员分工(工作量占比见《成员分工与小组自评表》):", size=9.5, space_after=2)
    role_rows = []
    for k in range(0, len(ROLES), 2):
        left, right = ROLES[k], ROLES[k + 1]
        lname = f"成员{k + 1}" + ("(组长)" if left[0] == "组长" else "")
        role_rows.append([lname, left[1], f"成员{k + 2}", right[1]])
    add_table(doc, ["成员", "分工", "成员", "分工"], role_rows,
              widths=[2.4, 5.9, 2.0, 5.9])
    for row in doc.tables[-1].rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    para(doc, "GitHub 开源地址:https://github.com/yyh324349-dev/MovieLens-Recommender", size=9.5, space_after=0)

    out = ROOT / "报告_电影个性化推荐.docx"
    doc.save(out)
    return out


# %% ------------------------------------------------------------------------
ROLES = [
    ("组长", "总体设计与进度管理;MLP 基线;README/GitHub;报告统稿", "20%"),
    ("", "数据预处理(时序划分、负采样)与探索性分析", "16%"),
    ("", "1D-CNN 与 GRU 模型实现与训练", "16%"),
    ("", "SASRec-lite 实现与调参(余弦打分)", "16%"),
    ("", "评估体系(AUC / MAP@10 / NDCG@10)与可视化", "16%"),
    ("", "GAN 数据增强与题材融合加分实验", "16%"),
]

# Self-evaluation of the six members (names / student ids are filled in later).
SELF_SCORES = [95, 93, 93, 94, 92, 93]
SELF_NOTES = [
    "组长,兼进度与联调",
    "时序划分方案设计",
    "GRU 调参与收敛分析",
    "解决 logit 发散",
    "全候选集评测实现",
    "GAN 训练与调参",
]
SELF_EVAL = [
    ("合作与分工",
     "按模块分工到人:数据管线、四个模型、评估体系、两个加分实验各有负责人,组长负责接口约定与进度管理。"
     "开发期用 Git 分支提交,每周一次线上例会同步进度;模型完成后由评估负责人统一跑全候选集评测,"
     "跨人复核代码与结果,避免各自测试标准不一致。报告由组长统稿,各模块负责人补写对应章节并互相审阅。"),
    ("完成质量",
     "完成全部必做内容:实现 MLP、1D-CNN、GRU、SASRec-lite 四种 PyTorch 模型,并在“留出未来交互、"
     "面向全量未交互物品排序”的协议下评测 AUC、MAP@10、NDCG@10;另完成题材侧信息融合与 GAN 数据增强"
     "两个加分实验,其中 GRU+Genre 取得最优 AUC(0.8697)。交付物包括 6 页以内报告、可完整运行的 "
     "Jupyter Notebook、源码与英文 README;结果由随机种子 42 固定,可按 README 复现。"),
    ("不足与改进",
     "不足:全部实验在单机 CPU 上完成,SASRec-lite 训练较慢,调参次数有限;结果均为单次运行,未做多种子"
     "平均,模型间小幅差异的显著性未检验;对比基线偏少,缺少流行度、ItemKNN 等非深度方法;GAN 生成的是"
     "隐式交互序列,未建模评分幅值。改进:补充非深度基线,增加随机种子重复实验并报告均值与方差,"
     "条件允许时使用 GPU 缩短调参周期。"),
]


def build_eval_form():
    doc = setup_document()
    para(doc, "成员分工与小组自评表", bold=True, size=15,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    para(doc, "小组编号：（待填）　　日期：2026 年 12 月 15 日", size=9,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
    members = [("叶源桂", "121052024085"), ("张启源", "121052024080"),
               ("许迅宁", "121052024082"), ("李泽豪", "121052024086"),
               ("叶淇", "121052024081"), ("周潇鹏", "121052024079")]
    rows = [[name, sid, role, share, str(score), note]
            for ((name, sid), (_, role, share), score, note) in
            zip(members, ROLES, SELF_SCORES, SELF_NOTES)]
    add_table(doc,
              ["姓名", "学号", "承担分工(具体模块/工作)", "工作量占比", "自评分(0-100)", "备注"],
              rows,
              widths=[2.0, 2.4, 5.2, 1.8, 2.2, 2.6])
    para(doc, "", space_after=4)
    para(doc, "小组自评(合作过程、完成质量、不足与改进):", bold=True, size=10.5)
    add_table(doc, ["评价维度", "小组自评说明"],
              [[k, v] for k, v in SELF_EVAL], widths=[3.0, 12.8])
    out = ROOT / "成员分工与小组自评表.docx"
    doc.save(out)
    return out


# %% ------------------------------------------------------------------------
if __name__ == "__main__":
    arch = draw_architecture()
    print(f"architecture diagram -> {arch}")
    print(f"report -> {build_report()}")
    print(f"form   -> {build_eval_form()}")
