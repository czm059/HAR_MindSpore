# -*- coding: utf-8 -*-
"""按课程报告模板生成一份新的 DOCX 报告（内容为本项目最新结果）。"""
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

SRC = Path(r"C:\Users\崔紫萌\Downloads\课程报告模板.docx")
OUT = Path(r"C:\Users\崔紫萌\Desktop\机器学习小组作业\HAR_MindSpore\docs"
           r"\课程报告_基于MindSpore的人体活动识别.docx")

BODY_FONT = "楷体"
HEAD_FONT = "黑体"
SIZE_BODY = Pt(9.5)
SIZE_SMALL = Pt(8.5)


def style_run(run, font=BODY_FONT, size=SIZE_BODY, bold=False):
    run.font.name = font
    run.font.size = size
    run.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font)
    rfonts.set(qn("w:ascii"), font)
    rfonts.set(qn("w:hAnsi"), font)
    return run


def clear_cell(cell):
    for p in list(cell.paragraphs)[1:]:
        p._element.getparent().remove(p._element)
    p0 = cell.paragraphs[0]
    for r in list(p0.runs):
        r._element.getparent().remove(r._element)


def add_para(cell, text="", font=BODY_FONT, size=SIZE_BODY, bold=False,
             space_before=0, space_after=2, indent_first=False, align=None):
    p0 = cell.paragraphs[0]
    reuse = len(cell.paragraphs) == 1 and not p0.text.strip() and not p0.runs
    p = p0 if reuse else cell.add_paragraph()
    if align is not None:
        p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.08
    if indent_first:
        pf.first_line_indent = Pt(21)
    if text:
        style_run(p.add_run(text), font=font, size=size, bold=bold)
    return p


def add_bullet(cell, head, body):
    p = cell.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(1.5)
    pf.line_spacing = 1.08
    pf.left_indent = Pt(10)
    style_run(p.add_run("· "), size=SIZE_BODY)
    if head:
        style_run(p.add_run(head), size=SIZE_BODY, bold=True)
    style_run(p.add_run(body), size=SIZE_BODY)
    return p


def shade(cell, hex_color="F2F2F2"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.makeelement(qn("w:shd"), {qn("w:val"): "clear",
                                          qn("w:color"): "auto",
                                          qn("w:fill"): hex_color})
    tc_pr.append(shd)


def set_table_borders(table, color="808080", sz="4"):
    """模板里没有 'Table Grid' 样式，手动写表格边框"""
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.makeelement(qn("w:tblBorders"), {})
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = borders.makeelement(qn(f"w:{edge}"), {
            qn("w:val"): "single", qn("w:sz"): sz,
            qn("w:space"): "0", qn("w:color"): color})
        borders.append(el)
    tbl_pr.append(borders)


def prevent_row_split(table, start_row=0):
    """让指定行尽量不跨页断开（行高超过一页时 Word 会自动忽略）

    只对「成果」「总结」这两行生效：项目介绍/负责内容本身超过一页，
    强制不跨页会把整块推到下一页、把封面页留成空白。
    """
    for row in list(table.rows)[start_row:]:
        tr_pr = row._tr.get_or_add_trPr()
        if tr_pr.find(qn("w:cantSplit")) is None:
            tr_pr.append(tr_pr.makeelement(qn("w:cantSplit"), {}))


def main():
    doc = Document(str(SRC))
    table = doc.tables[0]
    prevent_row_split(table, start_row=3)

    # ---------- 表头信息行：补上占位（学生自行填写） ----------
    for p in doc.paragraphs:
        if p.text.startswith("学号"):
            for r in p.runs:
                if r.text.strip().startswith("学号"):
                    r.text = "学号：＿＿＿＿　姓名：＿＿＿＿　专业：＿＿＿＿　班级：＿＿＿　第 ＿ 周"
                else:
                    r.text = ""
            break

    # ---------- 1 项目名称 ----------
    c = table.cell(0, 1)
    clear_cell(c)
    add_para(c, "基于 MindSpore 与方位不变特征的人体活动识别系统", bold=True, size=Pt(11))
    add_para(c, "——从公开胸戴数据集到手机端网页演示", size=SIZE_SMALL, space_after=0)

    # ---------- 2 项目介绍以及个人贡献 ----------
    c = table.cell(1, 1)
    clear_cell(c)
    add_para(c, "（一）选题背景与实际意义", bold=True)
    add_para(c,
             "本项目的目标是：用手机里的加速度传感器，自动判断人此刻在走路、上楼梯、骑车还是跑步。"
             "这类能力有直接的现实用途，例如校园跑/健身记录的自动识别，以及“骑车代跑”的防作弊。"
             "选择该主题有三个原因：一是传感器数据易获取、任务边界清楚；二是它能完整覆盖"
             "“数据处理—模型训练—部署导出”的全流程，适合作为 MindSpore 的实践载体；三是在实测中"
             "我们发现“模型在训练设备上很准、换到手机就不准”，这个跨设备问题本身具有工程价值，"
             "也成为本报告的主线。", indent_first=True)

    add_para(c, "（二）数据", bold=True)
    add_para(c,
             "训练数据为 UCI mHealth 公开数据集（10 名被试、50 Hz 胸戴三轴加速度）。我们采用两个类别集："
             "7 类（站/坐/躺/走/楼梯/骑车/跑步，共 1398 个 3 秒窗）用于与深度模型对比；"
             "4 类部署集（走/楼梯/骑车/跑步，共 798 窗）用于实际应用，静态活动交给 GPS 判定。"
             "测试数据为我们 4 名成员用手机自采的 54 段记录（每段 30 秒、单一活动），"
             "并标注佩戴位置：前裤袋 19 段、手持看屏 12 段、背包 10 段、手持摆动 10 段、混合 3 段。", indent_first=True)

    add_para(c, "（三）方法与主要结果", bold=True)
    add_para(c,
             "方法上并行两条路线。第一条是 MindSpore 深度路线：1D-CNN、两层 MLP、双向 LSTM，"
             "统一用留一被试（LOSO）协议评估，最终模型导出为 MindIR 并做独立推理验证。"
             "第二条是特征路线：以三轴加速度的模值构造 20 维方位不变特征，训练随机森林，用于长段活动时间线。", indent_first=True)
    add_bullet(c, "胸戴 7 类（LOSO）：", "CNN 79.11%、BiLSTM 79.76%、MLP 51.72%，26 维特征 + SVM 83.19%；")
    add_bullet(c, "胸戴 4 类部署集：", "特征通路 98.87%，CNN 87.34%；")
    add_bullet(c, "手机跨设备（完全未用手机数据训练）：", "单段 40/52 = 77%，时间覆盖率 77%；")
    add_bullet(c, "用手机数据做个性化校准后：", "按“被试×类别”留 15 段封存集，"
                             "通用模型 80% → 个性化模型 93%；留一被试（跨人）79%"
                             "（加了其他 3 人的手机数据后，仅比只用胸戴的 77% 高 1 段，见下）；")
    add_bullet(c, "长段识别：", "120 秒四活动演示四段全对，边界误差 +4.5 / −0.5 / 0 秒。")

    add_para(c, "（四）结论", bold=True)
    add_para(c,
             "① 跨设备场景下，方位不变的手工特征显著优于原始波形 CNN，这与“深度模型一定更好”的直觉相反；"
             "② 准确率的主导因素是手机佩戴位置与个体差异，而不是模型容量；"
             "③ 把收集到的手机数据加入训练能带来 10 个百分点以上的提升，但必须保留不参与训练的封存集——"
             "本项目实测，若把考卷也拿去训练，同一份封存集可以做出 100% 的虚高结果，这是最值得记录的教训。", indent_first=True)

    add_para(c, "（五）个人贡献", bold=True)
    add_para(c,
             "负责数据采集规范制定与手机数据清洗（命名、位置、标签统一）；完成特征消融实验"
             "（26 维→20 维，去掉对朝向敏感的逐轴特征）；实现长段活动时间线与边界强度校正；"
             "开发本地网页应用（上传 CSV / 实时录制 / 演示回放三种输入）；完成 MindIR 独立推理验证；"
             "设计三套评估协议（随机划分 / 留一段 / 留一被试）与个性化模型的训练-封存划分；"
             "承担全部实验数据整理与本报告撰写。", indent_first=True)

    # ---------- 3 负责内容 ----------
    c = table.cell(2, 1)
    clear_cell(c)
    add_para(c, "一、数据与工程", bold=True)
    add_bullet(c, "训练数据管线：", "读取 mHealth 压缩包 → 按活动编码分段 → 不重叠 3 秒窗（150 点）→ 张量 (N,3,150)；"
                          "标准化参数只在训练折上拟合，避免数据泄漏。")
    add_bullet(c, "手机数据管线：", "任意采样率重采样至 50 Hz → 重力轴对齐（可选）→ 切窗；"
                          "统一目录与命名规范，标签 run 统一映射为 jog，static 记为类外不计入准确率。")
    add_bullet(c, "数据扩容：", "手机数据由 36 段扩充到 54 段（新增 18 段，含新被试 P03），"
                        "按“位置×活动”补齐缺失组合。")

    add_para(c, "二、特征与模型", bold=True)
    add_bullet(c, "特征设计：", "全部基于三轴加速度模值（方位不变），20 维 = 时域 9 + 频域 3 + 扩展 8"
                        "（偏度/峰度/中位数、低中高频带能量占比、谱熵、样本熵）。")
    add_bullet(c, "特征消融：", "原始 26 维含 6 个逐轴统计量（逐轴标准差、逐轴过零率），对手机朝向敏感；"
                        "去掉后跨设备整段准确率 59%→62%（旧数据 36 段），本域胸戴精度几乎不变（98.25%→98.12%）。")
    add_bullet(c, "分类器：", "随机森林（300 棵、固定随机种子 42）作为部署模型；"
                       "SVM/GBDT 作为对比。选择随机森林而非深度模型，是跨设备实验后的工程决策。")

    add_para(c, "三、长段活动时间线", bold=True)
    add_bullet(c, "分段算法：", "3 秒窗 / 1 秒步长滑窗 → 逐窗概率 → ±1 窗多数投票平滑 → 合并相邻同标签段 → "
                        "短段并入置信度更高的邻段。")
    add_bullet(c, "两个已修复的逻辑缺陷：", "合并短段曾误删邻段（时间线开头整段消失）、并沿用短段标签"
                                "（3 秒抖动把后续 30 秒的段改名）。")
    add_bullet(c, "边界校正：", "用 0.5~8 Hz 模值 RMS 突变点校正边界滞后，仅对两侧 ≥10 秒的边界、"
                        "录音 ≥45 秒时启用；120 秒演示平均边界误差 4.3→1.8 秒，不影响单活动录音指标。")
    add_bullet(c, "推理窗口：", "训练仍用 3 秒窗，推理改为 2 秒窗 / 0.5 秒步长（经网格搜索与"
                        "训练-推理窗口匹配实验确定）；段级正确 67%→77%、单活动录音平均输出段数"
                        " 2.08→1.63、演示边界误差 4.0→2.8 秒。")
    add_bullet(c, "单段与长段分流：", "小于 60 秒的录音按「单段识别」处理（整段概率均值判定），"
                            "只给一个结论；更长的录音才走时间线。避免 30 秒的单活动片段被切成 3~7 段。")

    add_para(c, "四、部署与呈现", bold=True)
    add_bullet(c, "MindIR：", "把标准化“烤”进计算图导出部署模型，并编写独立推理脚本：单独进程中仅加载 .mindir"
                       "即可推理，与训练侧 checkpoint 的输出最大概率差 2.05e-08，证明导出文件与训练模型等价。")
    add_bullet(c, "网页应用：", "零依赖本地服务（Python 标准库 + 已装依赖），支持上传 CSV、浏览器实时录制、"
                        "预录数据实时回放三种输入，输出分段时间线、逐秒置信度与段级结论。")

    add_para(c, "五、评估协议（本项目的核心方法学工作）", bold=True)
    add_bullet(c, "三套划分对照：", "随机划分 / 留一段 / 留一被试，用于说明随机划分会显著高估泛化能力。")
    add_bullet(c, "个性化模型：", "按“被试 × 类别”分层留出 15 段封存集，其余 37 段参与训练，"
                         "得到“通用 80% / 个性化 93%”两组可信数字。")
    add_bullet(c, "泄漏演示：", "额外训练一个包含考卷的全量模型，在同一封存集上得到 100%，"
                        "用来说明“不能拿参与训练的数据当考卷”。")
    add_bullet(c, "混合录音测试：", "用真实手机数据首尾拼接造出 7 组多活动录音（24~90 秒），"
                          "活动序列 7/7 正确，边界误差 0~4 秒；单活动录音仍只给一个结论。")
    add_bullet(c, "跨人对照片（同口径）：", "只用胸戴（设备与人都没见过）77%；再加入其他 3 人的手机数据"
                                "（设备见过、人没见过）79%——只多对 1 段，且个体差异极大"
                                "（P02 58%→75%、P04 72%→94%，但 P01 88%→69%、P03 100%→67%）。"
                                "说明「位置/设备」是主要矛盾，「换人」是次要矛盾，"
                                "4 人的样本量也还不足以稳定估计个人差异。")

    add_para(c, "六、遇到的主要问题与处理", bold=True)
    add_bullet(c, "numpy 版本：", "MindSpore 2.11 + numpy 2.x 在 Conv1d 梯度处崩溃（ABI 不匹配），固定 numpy 1.26.4 解决。")
    add_bullet(c, "训练发散：", "全量 300 轮、学习率 0.02 时 loss 发散并出现 NaN；回退 80 轮、1e-3 后恢复。")
    add_bullet(c, "权重静默不加载：", "加载到 wrapper 子 Cell 时参数名多出前缀，权重未生效却不报错，导出的是随机权重模型；"
                            "改为先加载裸模型再包装，并加导出后一致性冒烟测试。")
    add_bullet(c, "路径与合并逻辑：", "MindSpore 的导出与 MindIR 加载均不支持含中文的路径（内部按窄字符打开文件），"
                            "改为导出用 ASCII 相对名、推理时复制到纯 ASCII 目录；时间段合并曾误删邻段、"
                            "并错误沿用短段标签，已修正并加单元级验证。")
    add_bullet(c, "模型选型已收敛：", "在同一部署链路上比较了类别加权（balanced 73%、自定义 71%）、"
                             "SVM(rbf) 60%、GBDT 63%、软投票 69%，均低于当前随机森林的 77%，"
                             "因此不再更换分类器。")
    add_bullet(c, "概率未校准：", "以 0.55 为界，低置信段的正确率 78%、高置信段 76%，两者无差异；"
                        "说明模型输出的概率没有校准，不能据此判断某一段是否可靠。"
                        "我们因此没有在界面上提供“低置信→建议复核”的误导性提示。")

    add_para(c, "七、复现方式", bold=True)
    add_bullet(c, "环境：", "Python 3.11 + MindSpore 2.11.0（CPU）+ numpy 1.26.4（numpy 2.x 会崩），"
                      "依赖见 requirements.txt。")
    add_bullet(c, "网页：", "python app.py --port 8000，浏览器打开 http://127.0.0.1:8000；"
                      "/?demo 为一键演示，支持上传 CSV 与实时录制。")
    add_bullet(c, "实验：", "10_phone_rank（数据排名）、13_web_batch_test（网页端批量评测）、"
                      "18_personalized_split（个性化模型）、19_decode_grid / 21_window_match"
                      "（解码与窗口）、22_model_improve（模型选型）、09 / 11（时间线与演示页）。")

    # ---------- 4 成果 ----------
    c = table.cell(3, 1)
    clear_cell(c)
    add_para(c, "（一）关键实验数据", bold=True, space_after=4)

    rows = [
        ("场景", "协议", "结果", "说明"),
        ("胸戴 7 类", "留一被试", "CNN 79.11% / SVM 83.19%", "深度 vs 传统"),
        ("胸戴 4 类", "留一被试", "特征 98.87% / CNN 87.34%", "部署类集"),
        ("手机 4 类", "未用手机数据训练", "77%（40/52）", "跨设备现状"),
        ("手机 4 类", "留封存 15 段", "通用 80% → 个性化 93%", "校准收益"),
        ("手机 4 类", "留一被试", "79%（41/52）", "跨人泛化"),
    ]
    inner = c.add_table(rows=len(rows), cols=4)
    set_table_borders(inner)
    inner.autofit = False
    inner.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Pt(56), Pt(88), Pt(168), Pt(66)]
    for ri, row in enumerate(rows):
        for ci, txt in enumerate(row):
            cell = inner.cell(ri, ci)
            cell.width = widths[ci]
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            style_run(p.add_run(txt), size=SIZE_SMALL, bold=(ri == 0))
            if ri == 0:
                shade(cell)
    add_para(c, "", size=Pt(4), space_after=0)

    add_para(c, "（二）交付物", bold=True)
    add_bullet(c, "代码：", "数据处理、特征、模型训练、评估、长段识别、网页服务等 18 个脚本与 8 个模块，"
                      "全部可复现（固定随机种子）。")
    add_bullet(c, "模型文件：", "MindIR 部署模型与标准化参数；个性化随机森林模型（含训练/封存清单）。")
    add_bullet(c, "演示：", "本地网页（分段结果可视化）；120 秒四活动演示片段。")
    add_bullet(c, "文档：", "实验记录（特征消融、位置建模、微调对照、划分协议）与原始结果文件。")

    add_para(c, "（三）主要结论", bold=True)
    add_para(c,
             "1. 跨设备场景下，方位不变特征（26/20 维 + 随机森林）优于端到端 CNN，且轻量、可解释；"
             "2. 佩戴位置是准确率的第一主导因素（背包 89%、前裤袋 89%、手持看屏 73%、手摆 60%、混合 33%）；"
             "3. 骑车与楼梯最易混淆（骑车 72%、楼梯 75%），二者节奏相近；"
             "4. 个性化校准收益显著（80%→93%），但必须与封存集配合，否则数字不可信。", indent_first=True)

    # ---------- 5 总结 ----------
    c = table.cell(4, 1)
    clear_cell(c)
    add_para(c, "（一）完成情况", bold=True)
    add_para(c,
             "完成了“公开数据集训练 → 跨设备验证 → 长段识别 → 部署导出 → 网页演示”的闭环。"
             "MindSpore 部分覆盖 CNN/MLP/BiLSTM 三条深度路线、LOSO 评估、GRAPH 与 PYNATIVE 对比、"
             "MindIR 导出与独立推理验证；应用部分选择了在跨设备测试中表现更好的特征通路。", indent_first=True)

    add_para(c, "（二）局限", bold=True)
    add_bullet(c, "楼梯与手持看屏：", "楼梯 9/12、骑车 13/18 正确；手持看屏的走路/跑步在物理上缺信息"
                             "（手机几乎不动），两段实测 0/10，无法靠模型解决。")
    add_bullet(c, "数据规模：", "手机数据 54 段、4 人，其中一名被试无骑车记录，跨被试结论的样本仍偏小。")
    add_bullet(c, "类别外活动：", "模型没有拒识能力，静止或未知活动会被自信地判成某个已知类别。")

    add_para(c, "（三）后续工作", bold=True)
    add_para(c,
             "① 按“位置 × 活动”继续补录（优先前裤袋/背包的骑车与楼梯），并增加被试数量；"
             "② 引入 GPS 速度作为补充分支，解决低幅活动的物理盲区；"
             "③ 增加“未知/拒绝”类实现开放集识别；"
             "④ 把个性化校准做进网页交互（用户录 4 段即可生成专属模型）。", indent_first=True)

    add_para(c, "（四）收获", bold=True)
    add_para(c,
             "本项目最大的收获不是某个模型的准确率，而是学会了如何“诚实地评估”：先想清楚模型在什么数据上训练、"
             "又在什么数据上测试，再谈效果。我们曾因评估协议不当得到虚高的数字，也通过留一被试与封存集把它纠正回来。",
             indent_first=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print("saved:", OUT)
    print("size KB:", round(OUT.stat().st_size / 1024, 1))


if __name__ == "__main__":
    main()
