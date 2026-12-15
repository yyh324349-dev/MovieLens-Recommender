# -*- coding: utf-8 -*-
"""生成大作业汇报 PPT：基于用户评分序列的电影个性化推荐预测。"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from lxml import etree
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "results" / "figs"
OUT = ROOT / "小组作业汇报_电影个性化推荐.pptx"

FONT = "Microsoft YaHei"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
BLUE = RGBColor(0x4C, 0x72, 0xB0)
ORANGE = RGBColor(0xE0, 0x7B, 0x39)
GREEN = RGBColor(0x2E, 0x7D, 0x5B)
RED = RGBColor(0xC4, 0x4E, 0x52)
INK = RGBColor(0x2B, 0x33, 0x40)
GRAY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xF2, 0xF6, 0xFB)
LIGHT2 = RGBColor(0xFB, 0xEF, 0xE4)
LINE = RGBColor(0xD9, 0xE0, 0xEA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

TOTAL = 16
_page = [0]


# --------------------------------------------------------------------- helpers
def rect(slide, x, y, w, h, fill=None, line=None, rounded=False, radius=0.08,
         line_w=0.75):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            shape.adjustments[0] = radius
        except Exception:
            pass
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_w)
    shape.shadow.inherit = False
    return shape


def _style_run(run, size=16, color=INK, bold=False, italic=False, name=FONT):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    f.name = name
    rPr = run._r.get_or_add_rPr()
    latin = rPr.find(qn("a:latin"))
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
        if latin is not None:
            latin.addnext(ea)
    ea.set("typeface", name)


def add_text(slide, x, y, w, h, content, size=16, color=INK, bold=False,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.18,
             space_after=6, name=FONT, italic=False):
    """content: str (may contain \n) or list of str (one per paragraph)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    lines = content if isinstance(content, list) else content.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = line
        _style_run(r, size=size, color=color, bold=bold, name=name, italic=italic)
    return tb


def add_bullets(slide, x, y, w, h, items, size=16, color=INK, gap=10,
                dot_color=ORANGE, spacing=1.2):
    """Custom bullets: small orange square + text in one paragraph."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = spacing
        p.space_after = Pt(gap)
        r1 = p.add_run()
        r1.text = "▪ "
        _style_run(r1, size=size, color=dot_color, bold=True)
        r2 = p.add_run()
        r2.text = item
        _style_run(r2, size=size, color=color)
    return tb


def chrome(slide, title, section="", page=True):
    """Common top title + footer."""
    rect(slide, 0.55, 0.42, 0.09, 0.56, fill=ORANGE)
    add_text(slide, 0.8, 0.28, 9.2, 0.85, title, size=26, color=NAVY,
             bold=True, anchor=MSO_ANCHOR.MIDDLE)
    if section:
        add_text(slide, 9.2, 0.42, 3.6, 0.4, section, size=12, color=GRAY,
                 align=PP_ALIGN.RIGHT)
    # footer
    ln = slide.shapes.add_connector(1, Inches(0.6), Inches(7.06),
                                    Inches(12.73), Inches(7.06))
    ln.line.color.rgb = LINE
    ln.line.width = Pt(0.75)
    add_text(slide, 0.6, 7.1, 7.5, 0.3,
             "基于用户评分序列的电影个性化推荐预测  |  深度学习小组作业",
             size=9, color=GRAY)
    if page:
        add_text(slide, 11.7, 7.1, 1.03, 0.3,
                 "%02d / %02d" % (len(prs.slides), TOTAL), size=9, color=GRAY,
                 align=PP_ALIGN.RIGHT)


def add_pic(slide, path, x, y, w=None, h=None):
    img = Image.open(path)
    iw, ih = img.size
    if w is not None and h is None:
        h = w * ih / iw
    elif h is not None and w is None:
        w = h * iw / ih
    slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                             Inches(w), Inches(h))
    return w, h


def notes(slide, text):
    # 演讲备注已按要求移除，不再写入每页备注
    return None


def set_cell(cell, text, size=12.5, color=INK, bold=False,
             align=PP_ALIGN.CENTER, fill=None, name=FONT):
    cell.margin_left = cell.margin_right = Inches(0.05)
    cell.margin_top = cell.margin_bottom = Inches(0.02)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = cell.text_frame
    tf.word_wrap = True
    lines = text.split("\n")
    tf.clear()
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = 1.05
        r = p.add_run()
        r.text = line
        _style_run(r, size=size, color=color, bold=bold, name=name)
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    return cell


def add_table(slide, x, y, w, h, data, col_w, row_h=None, header_size=12.5,
              body_size=12.5, header_fill=NAVY, header_color=WHITE,
              header_aligns=None, body_aligns=None, highlights=None,
              stripe=True, first_col_bold=True):
    """data: list of rows; first row is header."""
    rows, cols = len(data), len(data[0])
    gshape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y),
                                    Inches(w), Inches(h))
    table = gshape.table
    # disable the default theme style banding effects where possible
    for j, cw in enumerate(col_w):
        table.columns[j].width = Inches(cw)
    if row_h:
        for i, rh in enumerate(row_h):
            table.rows[i].height = Inches(rh)
    highlights = highlights or {}
    for i in range(rows):
        for j in range(cols):
            cell = table.cell(i, j)
            if i == 0:
                al = (header_aligns[j] if header_aligns else PP_ALIGN.CENTER)
                set_cell(cell, str(data[i][j]), size=header_size, color=header_color,
                         bold=True, align=al, fill=header_fill)
            else:
                al = (body_aligns[j] if body_aligns else PP_ALIGN.CENTER)
                color, bold = INK, (j == 0 and first_col_bold)
                fill = WHITE if (not stripe or i % 2 == 1) else LIGHT
                if (i, j) in highlights:
                    color, bold = highlights[(i, j)]
                set_cell(cell, str(data[i][j]), size=body_size, color=color,
                         bold=bold, align=al, fill=fill)
    return table


def add_section_chip(slide, x, y, text, fill=LIGHT, color=NAVY, size=14,
                     w=None, h=0.45):
    if w is None:
        w = 0.30 * len(text) + 0.5
    shape = rect(slide, x, y, w, h, fill=fill, rounded=True, radius=0.25)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    _style_run(r, size=size, color=color, bold=True)
    return shape


# ===================================================================== slide 1
s = prs.slides.add_slide(BLANK)
_pic = None
# decorative band
rect(s, 0, 0, 13.333, 0.16, fill=NAVY)
add_text(s, 0.85, 0.95, 8, 0.45, "深度学习  ·  小组作业汇报", size=16,
         color=ORANGE, bold=True)
add_text(s, 0.85, 1.55, 11.8, 1.5,
         "基于用户评分序列的电影个性化推荐预测", size=44, color=NAVY, bold=True)
add_text(s, 0.85, 3.05, 11.5, 0.6,
         "从历史评分序列到每位用户的 Top-10 推荐", size=22, color=GRAY)
rect(s, 0.87, 3.85, 2.1, 0.07, fill=ORANGE)
add_text(s, 0.85, 4.35, 6.5, 0.95,
         ["汇报人：叶源桂（组长）",
          "小组成员：张启源　许迅宁　李泽豪　叶淇　周潇鹏"],
         size=16, color=INK, spacing=1.3, space_after=3)
add_text(s, 0.85, 5.45, 4, 0.4, "2026 年 12 月", size=14, color=GRAY)
# three stat cards on the right
for k, (num, lab) in enumerate([("610", "用户"), ("9,742", "部电影"),
                                 ("100,836", "条评分")]):
    x = 8.55 + k * 1.45
    rect(s, x, 4.3, 1.33, 1.35, fill=LIGHT, rounded=True, radius=0.12)
    add_text(s, x, 4.45, 1.33, 0.55, num, size=20, color=NAVY, bold=True,
             align=PP_ALIGN.CENTER)
    add_text(s, x, 5.05, 1.33, 0.35, lab, size=10.5, color=GRAY,
             align=PP_ALIGN.CENTER)
add_text(s, 0.85, 6.75, 11.8, 0.4,
         "MovieLens-Small  ·  PyTorch  ·  AUC / MAP@10 / NDCG@10", size=12, color=GRAY)
notes(s, "开场：各位老师同学好，我们组的题目是基于用户评分序列的电影个性化推荐预测。"
         "任务是根据 MovieLens-Small 中每个用户的历史评分序列，为每个人生成 Top-10 推荐清单。"
         "我代表小组汇报，大约 12 分钟。")

# ===================================================================== slide 2
s = prs.slides.add_slide(BLANK)
chrome(s, "目录", "CONTENTS")
items = [("01", "任务与数据", "任务定义 · 数据探索 · 时序划分与评估协议"),
         ("02", "模型与方法", "四个核心模型 · 两个加分实验 · 关键设计"),
         ("03", "实验结果", "指标总表 · 可视化 · 结果分析"),
         ("04", "总结与展望", "交付物 · 不足与改进方向 · 团队分工")]
for i, (num, head, sub) in enumerate(items):
    col, row = i % 2, i // 2
    x = 0.85 + col * 6.05
    y = 1.65 + row * 2.45
    rect(s, x, y, 5.65, 1.95, fill=LIGHT, rounded=True, radius=0.08)
    add_text(s, x + 0.3, y + 0.3, 1.2, 0.8, num, size=40, color=ORANGE, bold=True)
    add_text(s, x + 1.35, y + 0.33, 4.1, 0.6, head, size=24, color=NAVY, bold=True)
    add_text(s, x + 1.35, y + 1.05, 4.1, 0.6, sub, size=13, color=GRAY)
notes(s, "汇报分四部分：先讲任务和数据，再讲模型和两个加分实验，然后是实验结果与分析，最后是总结、不足和分工。")

# ===================================================================== slide 3
s = prs.slides.add_slide(BLANK)
chrome(s, "任务定义：预测用户接下来最可能喜欢的电影", "01  任务与数据")
cards = [
    ("输入", "按时间排序的用户评分序列\nuserId / movieId / rating / timestamp", BLUE),
    ("输出", "为 610 名用户各生成 Top-10 清单\n只从该用户从未交互的电影中推荐", ORANGE),
    ("评价指标", "AUC、MAP@10、NDCG@10\n全候选集排序，不做负采样评估", GREEN),
    ("核心难点", "兴趣会随时间演化 · 数据 98.3% 稀疏\n长尾物品多 · 要排全目录而不是抽样子集", NAVY),
]
for i, (head, body, col) in enumerate(cards):
    col_i, row_i = i % 2, i // 2
    x = 0.8 + col_i * 6.05
    y = 1.55 + row_i * 2.35
    rect(s, x, y, 5.65, 1.95, fill=LIGHT, rounded=True, radius=0.07)
    rect(s, x, y, 0.12, 1.95, fill=col)
    add_text(s, x + 0.35, y + 0.18, 4.9, 0.5, head, size=20, color=col, bold=True)
    add_text(s, x + 0.35, y + 0.78, 5.1, 1.05, body, size=14.5, color=INK,
             spacing=1.25, space_after=4)
add_text(s, 0.85, 6.45, 11.8, 0.45,
         "本质是序列推荐问题：建模用户兴趣随时间的动态变化。", size=15,
         color=ORANGE, bold=True)
notes(s, "任务定义：输入是用户历史评分序列，输出是为每个用户生成 Top-10 未交互电影。"
         "评价指标有三项：AUC 衡量全候选集上的排序质量，MAP@10 和 NDCG@10 衡量 Top-10 这一截断列表。"
         "难点在于兴趣动态、稀疏、长尾，而且我们要排的是全部约 9,500 个候选。")

# ===================================================================== slide 4
s = prs.slides.add_slide(BLANK)
chrome(s, "数据概览：高稀疏、头部集中、长尾明显", "01  任务与数据")
rect(s, 0.8, 1.25, 11.75, 0.6, fill=LIGHT, rounded=True, radius=0.3)
add_text(s, 1.05, 1.33, 11.3, 0.45,
         "610 名用户　·　9,742 部电影　·　100,836 条评分　·　98.3% 稀疏度",
         size=17, color=NAVY, bold=True, anchor=MSO_ANCHOR.MIDDLE)
add_bullets(s, 0.85, 2.2, 5.5, 4.3, [
    "评分范围 0.5～5.0，3.5 分以上占多数，整体偏向正面反馈。",
    "用户活跃度差异极大：最少 20 条，最多 2,698 条。",
    "物品侧呈典型长尾：少数热门片占据大量交互，大量冷门片很少被评分。",
    "题材以 Drama、Comedy 为主，为后面的题材融合提供侧信息。",
], size=15, gap=13)
# 2x2 EDA figures on the right
imgs = ["eda_rating_distribution.png", "eda_user_activity.png",
        "eda_item_popularity.png", "eda_genre_counts.png"]
for i, fn in enumerate(imgs):
    cx = 6.75 + (i % 2) * 2.95
    cy = 1.98 + (i // 2) * 2.42
    add_pic(s, FIGS / fn, cx, cy, w=2.72)
add_text(s, 6.75, 6.95, 6.0, 0.3,
         "图 1  EDA：评分分布、用户活跃度、物品长尾与题材频次", size=9.5, color=GRAY)
notes(s, "数据是 MovieLens-Small：610 个用户、9,742 部电影、100,836 条评分，稀疏度 98.3%。"
         "四张图分别看评分的分布、每个用户的评分数、物品流行度的长尾和题材频次。"
         "右侧两点很关键：活跃度差异极大，物品是长尾分布，这决定了后面的建模和评价方式。")

# ===================================================================== slide 5
s = prs.slides.add_slide(BLANK)
chrome(s, "数据划分与评估协议：按时间切分、全候选集排序", "01  任务与数据")
# timeline
add_text(s, 0.85, 1.28, 3, 0.35, "每个用户的交互按时间戳升序排列", size=13, color=GRAY)
by = 1.85
rect(s, 0.85, by, 6.5, 1.15, fill=BLUE, rounded=True, radius=0.08)
add_text(s, 1.05, by + 0.12, 6.1, 0.45, "训练集：其余约 98,396 条", size=20,
         color=WHITE, bold=True)
add_text(s, 1.05, by + 0.65, 6.1, 0.4, "用于学习用户偏好与序列模式", size=12.5, color=WHITE)
rect(s, 7.5, by, 2.1, 1.15, fill=GREEN, rounded=True, radius=0.08)
add_text(s, 7.55, by + 0.12, 2.0, 0.45, "验证集 1 条", size=19, color=WHITE, bold=True)
add_text(s, 7.55, by + 0.65, 2.0, 0.4, "逐 epoch 选模型", size=11.5, color=WHITE)
rect(s, 9.75, by, 2.75, 1.15, fill=ORANGE, rounded=True, radius=0.08)
add_text(s, 9.85, by + 0.12, 2.55, 0.45, "测试集 3 条", size=19, color=WHITE, bold=True)
add_text(s, 9.85, by + 0.65, 2.55, 0.4, "每用户最后 3 条正样本", size=11.5, color=WHITE)
add_text(s, 0.85, 3.15, 11.6, 0.35, "时间  →", size=12, color=GRAY)
add_bullets(s, 0.85, 3.62, 11.7, 3.2, [
    "时序切分：每个用户最后 3 条评分为测试正样本，之前 1 条为验证集。杜绝用未来预测过去的信息泄露。",
    "评估协议：把测试正样本与全部未交互物品一起排序，每个用户候选约 9,500 部，不抽样负例。",
    "指标：逐用户 ROC AUC 取平均；MAP@10 与 NDCG@10 在 Top-10 截断上以测试正样本为相关项计算。",
    "训练时负样本从未交互池均匀采样，测试正样本不会再作为负例出现。",
], size=15.5, gap=12)
notes(s, "数据划分上我们按时间戳切分：每个用户最后三条评分作为测试正样本，往前一条作为验证集，剩下约 98,396 条训练，这就杜绝了用未来预测过去的信息泄露。"
         "评估时，把一个用户的测试正样本和所有没交互过的物品放一起排序，大约 9,500 个候选，不做负采样，这样指标没有采样偏差。")

# ===================================================================== slide 6
s = prs.slides.add_slide(BLANK)
chrome(s, "模型总览：四个核心模型 + 两个加分实验", "02  模型与方法")
add_pic(s, FIGS / "model_architecture.png", 0.55, 1.32, w=8.75)
add_text(s, 0.75, 6.45, 8.4, 0.4,
         "图 2  模型总体结构：a 为 MLP 基线，b 为序列编码器，c 为绑定物品嵌入矩阵的内积打分层",
         size=9.5, color=GRAY)
add_text(s, 9.55, 1.35, 3.5, 0.4, "四个核心模型", size=16, color=ORANGE, bold=True)
add_bullets(s, 9.55, 1.82, 3.55, 2.7, [
    "MLP 基线：用户/物品嵌入拼接后过 MLP。",
    "1D-CNN：两层一维卷积抓局部模式。",
    "GRU：门控循环建模长程兴趣演化。",
    "SASRec-lite：因果自注意力看全历史。",
], size=12, gap=6, spacing=1.15)
add_text(s, 9.55, 4.7, 3.5, 0.4, "两个加分实验", size=16, color=ORANGE, bold=True)
add_bullets(s, 9.55, 5.15, 3.55, 1.6, [
    "GRU+Genre：融合电影题材侧信息。",
    "MLP+GAN：用合成用户序列做数据增强。",
], size=12, gap=6, spacing=1.15)
notes(s, "模型部分：基准是 MLP，也就是神经协同过滤的基础版；然后逐步引入序列建模能力：1D-CNN 抓局部模式，GRU 建模长程依赖，SASRec-lite 用两层因果自注意力直接看整个历史。"
         "在这四个模型之上，我们做了两个加分实验：融合题材侧信息的 GRU+Genre，以及用 GAN 合成用户序列做增强的 MLP+GAN。")

# ===================================================================== slide 7
s = prs.slides.add_slide(BLANK)
chrome(s, "模型细节与训练配置", "02  模型与方法")
data = [["模型", "核心结构", "训练目标", "轮数", "时长"],
        ["MLP", "用户/物品嵌入拼接 → 2 层 MLP → 1 维打分", "逐点 BCE，1 正 + 4 负", "6", "110.5 s"],
        ["1D-CNN", "嵌入序列 → 2×Conv1d，卷积核 3 → 全局最大池化", "下一物品 BCE，每步 1 负", "12", "145.4 s"],
        ["GRU", "嵌入序列 → GRU → 末时刻隐状态", "下一物品 BCE，每步 1 负", "12", "376.9 s"],
        ["SASRec-lite", "嵌入×√d + 位置嵌入 → 2 层因果自注意力", "下一物品 BCE，每步 1 负", "12", "1553.8 s"]]
add_table(s, 0.75, 1.5, 11.85, 3.9, data, col_w=[1.35, 4.5, 2.75, 0.95, 1.35],
          row_h=[0.62, 0.78, 0.78, 0.78, 0.78], header_size=13, body_size=12.5,
          body_aligns=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
add_text(s, 0.85, 5.72, 11.8, 0.4, "统一设置", size=15, color=ORANGE, bold=True)
add_bullets(s, 0.85, 6.12, 11.9, 0.9, [
    "嵌入维度 64 · 批大小 128 · Adam 学习率 1e-3 · 历史窗口 50 · 随机种子 42 · 验证集 AUC 选最优权重",
    "序列模型输出层与物品嵌入矩阵绑定，一次矩阵乘法完成全目录打分",
], size=12.5, gap=3, spacing=1.1)
notes(s, "这一页是四个模型的细节：MLP 是逐点二分类，每个正样本配 4 个负样本，训练 6 轮；三个序列模型都是下一物品预测，每一步配 1 个采样负样本，训练 12 轮。"
         "统一设置是嵌入 64 维、批大小 128、Adam 学习率 1e-3、窗口 50、种子 42，并且每轮用验证集 AUC 保留最优权重。所有模型的输出层都与物品嵌入绑定。")

# ===================================================================== slide 8
s = prs.slides.add_slide(BLANK)
chrome(s, "两个加分实验：题材融合与 GAN 数据增强", "02  模型与方法")
rect(s, 0.75, 1.4, 5.85, 5.3, fill=LIGHT, rounded=True, radius=0.05)
rect(s, 0.75, 1.4, 5.85, 0.72, fill=BLUE, rounded=True, radius=0.05)
add_text(s, 1.0, 1.47, 5.4, 0.55, "加分一 · GRU + Genre", size=19, color=WHITE, bold=True)
add_bullets(s, 1.0, 2.3, 5.35, 4.2, [
    "物品表示 = 协同过滤嵌入 + 题材 multi-hot 的线性投影。",
    "投影零初始化：训练从纯协同过滤状态开始，平滑吸收侧信息。",
    "对嵌入估计不准的长尾物品，题材先验尤其有价值。",
], size=14.5, gap=8)
rect(s, 1.0, 4.95, 5.35, 1.55, fill=WHITE, rounded=True, radius=0.06)
add_text(s, 1.2, 5.05, 5.0, 1.35,
         ["AUC  0.8386 → 0.8697",
          "NDCG@10  0.0211 → 0.0262 · 中位排名 610 → 460"],
         size=13.5, color=NAVY, bold=True, spacing=1.25)

rect(s, 6.9, 1.4, 5.85, 5.3, fill=LIGHT2, rounded=True, radius=0.05)
rect(s, 6.9, 1.4, 5.85, 0.72, fill=ORANGE, rounded=True, radius=0.05)
add_text(s, 7.15, 1.47, 5.4, 0.55, "加分二 · MLP + GAN", size=19, color=WHITE, bold=True)
add_bullets(s, 7.15, 2.3, 5.35, 4.2, [
    "生成器以训练好的 GRU 物品嵌入为输出基底，从噪声生成用户偏好画像。",
    "判别器区分真实与合成画像；取 400 名合成用户的 top-k 电影形成合成序列。",
    "合成序列作为额外正样本加入 MLP 训练。",
], size=14.5, gap=8)
rect(s, 7.15, 4.95, 5.35, 1.55, fill=WHITE, rounded=True, radius=0.06)
add_text(s, 7.35, 5.05, 5.0, 1.35,
         ["AUC  0.8558 → 0.8659 · 中位排名 532 → 518",
          "NDCG@10  0.0264 → 0.0247，头部精度略降"],
         size=13.5, color=NAVY, bold=True, spacing=1.25)
notes(s, "两个加分实验：左边是题材融合。我们把电影的题材 multi-hot 向量通过一个零初始化的线性层投影到嵌入空间，加到物品嵌入上。零初始化让模型从纯协同过滤开始，平稳吸收题材信息。结果 AUC 从 0.8386 提升到 0.8697，是全场最佳，中位排名从 610 提升到 460。"
         "右边是 GAN 数据增强：用一个画像 GAN 生成 400 个合成用户的偏好序列，作为额外正样本加入 MLP 训练。AUC 从 0.8558 提升到 0.8659，中位排名也从 532 变好到 518，但 NDCG@10 略有下降，因为 top-k 截断的合成画像偏热门。")

# ===================================================================== slide 9
s = prs.slides.add_slide(BLANK)
chrome(s, "实验结果：六种模型的全候选集表现", "03  实验结果")
data = [["模型", "AUC", "MAP@10", "NDCG@10", "Hit@10", "中位排名", "训练时长"],
        ["MLP", "0.8558", "0.0145", "0.0264", "0.0934", "531.5", "110.5 s"],
        ["1D-CNN", "0.8303", "0.0084", "0.0170", "0.0754", "711.0", "145.4 s"],
        ["GRU", "0.8386", "0.0110", "0.0211", "0.0820", "609.5", "376.9 s"],
        ["SASRec-lite", "0.8477", "0.0112", "0.0234", "0.1000", "582.5", "1553.8 s"],
        ["GRU+Genre", "0.8697", "0.0142", "0.0262", "0.0951", "460.0", "415.6 s"],
        ["MLP+GAN", "0.8659", "0.0133", "0.0247", "0.0885", "518.5", "147.3 s"]]
hl = {}
for (r, c) in [(1, 2), (1, 3), (4, 4), (5, 1), (5, 5)]:
    hl[(r, c)] = (ORANGE, True)
tb = add_table(s, 0.75, 1.45, 11.85, 4.4, data,
               col_w=[1.75, 1.45, 1.55, 1.65, 1.45, 1.5, 1.5],
               row_h=[0.62, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6],
               header_size=13.5, body_size=14, highlights=hl)
# highlight the two winning rows background
for r in (5, 1):
    for c in range(7):
        tb.cell(r, c).fill.solid()
        tb.cell(r, c).fill.fore_color.rgb = RGBColor(0xFD, 0xF1, 0xE6) if r == 5 else RGBColor(0xEE, 0xF5, 0xEE)
add_text(s, 0.85, 6.15, 11.8, 0.45,
         "橙色为各列最优值；GRU+Genre 整行底色标出全场最佳 AUC，MLP 底色标出最佳 NDCG@10。",
         size=11, color=GRAY)
add_text(s, 0.85, 6.55, 11.8, 0.4,
         "协议：leave-last-3-out 时序划分，全部未交互物品作为候选，610 名用户平均。训练时长为 CPU 单次运行。",
         size=11, color=GRAY)
notes(s, "这是总表。看几行关键数字：AUC 最高的是 GRU+Genre 0.8697，MLP+GAN 次之 0.8659；"
         "MAP@10 和 NDCG@10 最高的是 MLP 基线，分别是 0.0145 和 0.0264；Hit@10 最高的是 SASRec-lite 0.1000；中位排名最好的是 GRU+Genre 460。"
         "训练时长最长的是 SASRec-lite，1553.8 秒，是 GRU 的四倍左右。")

# ===================================================================== slide 10
s = prs.slides.add_slide(BLANK)
chrome(s, "图上看：各指标谁更强", "03  实验结果")
add_pic(s, FIGS / "metric_bars.png", 0.55, 1.22, w=6.9)
add_text(s, 0.65, 3.68, 7.0, 0.3, "图 3  关键指标对比", size=9.5, color=GRAY)
add_pic(s, FIGS / "loss_curves.png", 0.55, 4.0, w=5.4)
add_text(s, 0.65, 6.72, 5.5, 0.3, "图 4  各模型训练损失曲线", size=9.5, color=GRAY)
add_text(s, 7.75, 1.3, 4.9, 0.4, "四个观察", size=17, color=ORANGE, bold=True)
add_bullets(s, 7.75, 1.8, 4.95, 4.7, [
    "MLP：NDCG@10 0.0264、MAP@10 0.0145 均为最高。",
    "SASRec-lite：Hit@10 0.1000 最高，最擅长命中用户会喜欢的电影。",
    "GRU+Genre：AUC 0.8697 最高，中位排名 460 最好，整体排序质量最强。",
    "损失曲线：六个模型都平稳收敛；SASRec-lite 训练耗时最长。",
], size=14, gap=12, spacing=1.2)
notes(s, "把表画成图更直观：柱状图每个面板一个指标。左图看出 MLP 在 MAP 和 NDCG 上最高，GRU+Genre 在 AUC 上最高。"
         "下方损失曲线显示所有模型都平稳收敛。SASRec-lite 需要更多的训练时间，但 Hit@10 最高。")

# ===================================================================== slide 11
s = prs.slides.add_slide(BLANK)
chrome(s, "关键设计：SASRec-lite 为什么改用余弦打分", "02  模型与方法")
cards = [
    ("问题", "点积打分 + 绑定输出层", "用户向量 h 与正样本物品嵌入互相拉近，形成正反馈，logit 尺度不断放大。训练中曾出现 BCE 损失高于 24 的发散现象。", RED, LIGHT2),
    ("做法", "两边分别 L2 归一化", "把 h 与物品嵌入都归一化后做余弦相似度打分，分数被限制在 [-1,1]，模型只能靠“方向”排序，训练立刻稳定。", BLUE, LIGHT),
    ("代价与收益", "更稳，但更慢", "SASRec-lite 训练 1553.8 秒，约为 GRU 的 4 倍；换来的是 Hit@10 0.1000 的全场最高值。", GREEN, LIGHT),
]
for i, (tag, head, body, col, bg) in enumerate(cards):
    x = 0.7 + i * 4.1
    rect(s, x, 1.7, 3.85, 4.5, fill=bg, rounded=True, radius=0.06)
    rect(s, x, 1.7, 3.85, 0.09, fill=col)
    add_text(s, x + 0.25, 1.95, 3.3, 0.4, tag, size=13, color=col, bold=True)
    add_text(s, x + 0.25, 2.4, 3.35, 0.9, head, size=20, color=NAVY, bold=True,
             spacing=1.15)
    add_text(s, x + 0.25, 3.55, 3.35, 2.4, body, size=14, color=INK,
             spacing=1.3)
    if i < 2:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 3.93),
                                Inches(4.05), Inches(0.38), Inches(0.3))
        ar.fill.solid()
        ar.fill.fore_color.rgb = ORANGE
        ar.line.fill.background()
        ar.shadow.inherit = False
add_text(s, 0.8, 6.45, 11.8, 0.45,
         "一句话：绑定输出层下，打分形式的选择本身就是重要的模型设计决策。",
         size=15, color=ORANGE, bold=True)
notes(s, "这一页讲一个训练中的坑。SASRec-lite 绑定输出层时，如果用普通的点积打分，用户向量和物品嵌入会互相拉大，logit 尺度失控，我们实验中 BCE 一度高于 24，模型发散。"
         "解决办法是把两边都做 L2 归一化，用余弦相似度打分，分数落在 -1 到 1，训练立刻稳定。代价是 SASRec 训练很慢，但它的 Hit@10 是全场最高的 0.1000。")

# ===================================================================== slide 12
s = prs.slides.add_slide(BLANK)
chrome(s, "结果分析：数字背后的四点结论", "03  实验结果")
rows = [
    ("1", "静态 MLP 在头部排序上很强", "NDCG@10 高达 0.0264。每个正样本配 4 个负样本，信号密度是序列模型的 4 倍；测试只留最后 3 部电影，头部排序更依赖静态亲和度。"),
    ("2", "序列模型胜在整体排序", "SASRec-lite 的 Hit@10 为 0.1000，全场最高；GRU+Genre 中位排名 460，明显优于 MLP 的 532，全目录排序质量更好。"),
    ("3", "题材融合是收益最确定的改进", "GRU → GRU+Genre：AUC 0.8386 → 0.8697，提升 3.1 个百分点；NDCG@10 0.0211 → 0.0262，中位排名 610 → 460。"),
    ("4", "GAN 增强有得有失", "MLP+GAN 的 AUC 0.8558 → 0.8659、中位排名 532 → 518 变好；但 NDCG@10 由 0.0264 降为 0.0247。合成画像按 top-k 截断，偏向热门物品，干扰了头部精确排序。"),
]
for i, (num, head, body) in enumerate(rows):
    y = 1.25 + i * 1.42
    rect(s, 0.8, y, 0.58, 0.58, fill=ORANGE, rounded=True, radius=0.2)
    add_text(s, 0.8, y + 0.04, 0.58, 0.5, num, size=22, color=WHITE, bold=True,
             align=PP_ALIGN.CENTER)
    add_text(s, 1.55, y - 0.06, 11.1, 0.45, head, size=17.5, color=NAVY, bold=True)
    add_text(s, 1.55, y + 0.45, 11.1, 0.85, body, size=13, color=INK,
             spacing=1.2)
notes(s, "四点分析：第一，MLP 的 NDCG 最高并不奇怪，因为它每个正样本有 4 个负样本、信号密度高，而且只留最后 3 部，头部排序更看静态亲和度。"
         "第二，把视野放到整个候选列表，序列模型更好：SASRec 的 Hit@10 最高，GRU+Genre 中位排名 460。"
         "第三，题材融合最稳，AUC 提升 3.1 个点。第四，GAN 增强让 AUC 和中位排名变好，但 NDCG 降了 0.0017，原因是合成画像偏热门。")

# ===================================================================== slide 13
s = prs.slides.add_slide(BLANK)
chrome(s, "交付物：每个用户的 Top-10 推荐清单", "04  总结与展望")
rect(s, 0.75, 1.35, 6.1, 5.35, fill=LIGHT, rounded=True, radius=0.04)
add_text(s, 1.0, 1.5, 5.6, 0.4, "示例：用户 1 的 Top-10 推荐", size=17,
         color=NAVY, bold=True)
recs = ["1. Shawshank Redemption, The (1994)　　3.079",
        "2. Aladdin (1992)　　2.600",
        "3. Titanic (1997)　　2.556",
        "4. Ace Ventura: Pet Detective (1994)　　2.548",
        "5. Twelve Monkeys (1995)　　2.485",
        "6. Godfather, The (1972)　　2.462",
        "7. Lord of the Rings: The Fellowship of the Ring (2001)　　2.421",
        "8. Monsters, Inc. (2001)　　2.366",
        "9. Stand by Me (1986)　　2.328",
        "10. Speed (1994)　　2.325"]
add_text(s, 1.0, 2.02, 5.7, 4.4, recs, size=11.5, color=INK, spacing=1.1,
         space_after=2)
add_text(s, 7.25, 1.45, 5.4, 0.4, "全量清单", size=17, color=ORANGE, bold=True)
add_bullets(s, 7.25, 2.0, 5.3, 4.6, [
    "文件：results/top10_all_users.csv，UTF-8 编码。",
    "规模：610 名用户 × 每人 10 条，共 6,100 行。",
    "字段：userId、rank、movieId、title、genres、score、model。",
    "由 NDCG@10 最优的 MLP 模型生成；6100 条推荐中没有一条是用户已经评过的电影。",
    "配套交付：metrics.json、全部图表、可复现代码与英文 README。",
], size=14, gap=10)
notes(s, "这一步是任务书要求的最终交付：为每个用户生成 Top-10 列表。我们导出了 results/top10_all_users.csv，610 个用户每个人 10 条，一共 6,100 行，字段有 userId、rank、movieId、title、genres、score、model。"
         "用的是 NDCG@10 最好的 MLP 模型。左边是用户 1 的示例，第 1 名是肖申克的救赎。我们检查过，没有任何一条推荐是该用户已经评过的电影。")

# ===================================================================== slide 14
s = prs.slides.add_slide(BLANK)
chrome(s, "不足与改进方向", "04  总结与展望")
rect(s, 0.75, 1.4, 5.85, 5.35, fill=LIGHT, rounded=True, radius=0.05)
add_text(s, 1.0, 1.55, 5.2, 0.4, "目前的不足", size=18, color=RED, bold=True)
add_bullets(s, 1.0, 2.1, 5.35, 4.4, [
    "每个用户只留 3 个测试正样本，指标绝对值偏低，逐用户 AUC 方差也较大。",
    "对比实验只有深度模型，缺少流行度、ItemKNN 等非深度基线。",
    "全部结果来自单次运行，没有做多种子重复实验，小幅差异是否显著未检验。",
    "GAN 生成的是隐式交互序列，没有建模 0.5～5.0 的评分幅值。",
], size=13.5, gap=9)
rect(s, 6.9, 1.4, 5.85, 5.35, fill=LIGHT2, rounded=True, radius=0.05)
add_text(s, 7.15, 1.55, 5.2, 0.4, "下一步可以怎么做", size=18, color=GREEN,
         bold=True)
add_bullets(s, 7.15, 2.1, 5.35, 4.4, [
    "补充流行度、ItemKNN 等基线，增加多种子重复并报告均值与方差。",
    "训练侧：更长序列窗口、更大嵌入、流行度自适应负采样。",
    "模型侧：完整 SASRec 训练技巧、用评分幅值作为注意力偏置。",
    "数据侧：条件 GAN 或 WGAN-GP；融合 tags、上映年份等特征。",
], size=13.5, gap=9)
notes(s, "不足方面：每个用户只有 3 个测试正样本，指标方差大；没有深度之外的基线；所有结果都是单次运行，没有做显著性检验；GAN 生成的是隐式交互而不是带分数的序列。"
         "改进方向对应着补基线、多种子、更长窗口和更大的嵌入，还可以尝试更完整的 SASRec 技巧和条件 GAN。")

# ===================================================================== slide 15
s = prs.slides.add_slide(BLANK)
chrome(s, "团队分工", "04  总结与展望")
data = [["成员", "分工", "占比"],
        ["叶源桂（组长）", "总体设计与进度管理；MLP 基线；README/GitHub；报告统稿", "20%"],
        ["张启源", "数据预处理，包括时序划分与负采样；探索性分析", "16%"],
        ["许迅宁", "1D-CNN 与 GRU 模型实现与训练", "16%"],
        ["李泽豪", "SASRec-lite 实现与调参，解决余弦打分稳定性问题", "16%"],
        ["叶淇", "评估体系建设与可视化，指标为 AUC、MAP@10、NDCG@10", "16%"],
        ["周潇鹏", "GAN 数据增强与题材融合两个加分实验", "16%"]]
add_table(s, 0.8, 1.5, 11.7, 4.6, data, col_w=[2.1, 8.0, 1.6],
          row_h=[0.55, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68],
          header_size=13.5, body_size=13.5,
          body_aligns=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.CENTER])
add_text(s, 0.85, 6.35, 11.8, 0.45,
         "占比合计 100%；详细分工与自评见《成员分工与小组自评表》。",
         size=12, color=GRAY)
notes(s, "最后是我们组的分工。我是组长叶源桂，负责总体设计、MLP 基线、README 和统稿。"
         "张启源负责数据预处理和 EDA，许迅宁做 1D-CNN 和 GRU，李泽豪做 SASRec-lite 与余弦打分的稳定性，叶淇负责评估与可视化，周潇鹏负责 GAN 和题材融合两个加分实验。")

# ===================================================================== slide 16
s = prs.slides.add_slide(BLANK)
_pic = None
rect(s, 0, 0, 13.333, 0.16, fill=NAVY)
add_text(s, 0.85, 2.35, 11.6, 1.2, "谢谢！", size=54, color=NAVY, bold=True)
add_text(s, 0.85, 3.55, 11.6, 0.6, "欢迎老师和同学批评指正", size=24, color=GRAY)
rect(s, 0.88, 4.4, 2.1, 0.07, fill=ORANGE)
add_text(s, 0.85, 4.8, 11.5, 1.2,
         ["基于用户评分序列的电影个性化推荐预测",
          "叶源桂　张启源　许迅宁　李泽豪　叶淇　周潇鹏"],
         size=16, color=INK, spacing=1.35, space_after=2)
notes(s, "我的汇报就到这里，谢谢各位老师和同学，欢迎提问。")

prs.save(OUT)
print("saved", OUT, "slides", len(prs.slides))
