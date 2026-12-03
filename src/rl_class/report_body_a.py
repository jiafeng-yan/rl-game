"""Report sections: cover page, abstract, table of contents, chapters 1-5."""

from __future__ import annotations

from datetime import datetime

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt
import numpy as np

from rl_class import configs
from rl_class.report_data import Ctx, ablation_lr_factor, load_probe
from rl_class.report_style import HEI, SONG, fmt, fmt_pm, pct, set_run_font


def _fold(value, base) -> str:
    """Ratio when both are positive, otherwise the absolute difference."""
    try:
        v, b = float(value), float(base)
    except (TypeError, ValueError):
        return "—"
    if not (np.isfinite(v) and np.isfinite(b)):
        return "—"
    if v > 0 and b > 0:
        return f"{v / b:.1f} 倍"
    return f"{v - b:.1f}"


TOC_LINES = [
    ("1  引言", 0), ("1.1  课题背景与意义", 1), ("1.2  研究内容", 1), ("1.3  主要工作与贡献", 1),
    ("2  强化学习与实验环境基础", 0), ("2.1  马尔可夫决策过程", 1), ("2.2  Gymnasium 接口规范", 1),
    ("2.3  实验平台与软件栈", 1),
    ("3  场景建模与难度分析", 0), ("3.1  为什么选择 MuJoCo 连续控制", 1), ("3.2  Walker2d-v5 环境建模", 1),
    ("3.3  HalfCheetah-v5 环境建模", 1), ("3.4  场景挑战性分析", 1),
    ("4  算法原理", 0), ("4.1  PPO", 1), ("4.2  SAC", 1), ("4.3  TD3", 1), ("4.4  DDPG", 1),
    ("4.5  四种算法的结构性差异", 1),
    ("5  实验设计与可复现性", 0), ("5.1  环境配置", 1), ("5.2  超参数设置", 1), ("5.3  评估协议", 1),
    ("5.4  计算资源与并行调度", 1), ("5.5  评价指标", 1),
    ("6  实验结果与分析", 0), ("6.1  学习曲线", 1), ("6.2  最终性能", 1), ("6.3  样本效率", 1),
    ("6.4  稳定性与方差", 1), ("6.5  等墙钟时间对比与计算成本", 1), ("6.6  行为与奖励分解", 1),
    ("6.7  跨环境对照", 1), ("6.8  训练过程诊断", 1),
    ("7  消融实验", 0), ("7.1  实验设置", 1), ("7.2  结果与分析", 1), ("7.3  PPO 的 rollout 长度与预算匹配", 1),
    ("7.4  SAC 的单参数扫描", 1), ("7.5  小结", 1),
    ("8  讨论", 0), ("8.1  工程选型建议", 1), ("8.2  失败模式", 1), ("8.3  实验局限", 1),
    ("9  结论与展望", 0),
    ("参考文献", 0),
    ("附录 A  项目结构与交付物", 0), ("附录 B  复现命令", 0), ("附录 C  完整实验明细", 0),
]


def cover(rep) -> None:
    doc = rep.doc
    for _ in range(2):
        doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(title.add_run("连续控制任务上的深度强化学习算法对比研究"), HEI, 26, bold=True)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(sub.add_run("—— 基于 Gymnasium / MuJoCo 的 PPO、SAC、TD3 与 DDPG 系统实验"), HEI, 14)

    for _ in range(6):
        doc.add_paragraph()

    info = [
        ("课程名称", "强化学习课程设计"),
        ("软件栈", "Python 3.10 · Gymnasium 1.1 · MuJoCo 3.17 · Stable-Baselines3 2.6 · PyTorch 2.6"),
        ("硬件环境", rep.ctx.meta["hardware"]),
        ("报告日期", datetime.now().strftime("%Y 年 %m 月 %d 日")),
    ]
    for label, value in info:
        line = doc.add_paragraph()
        line.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(line.add_run(f"{label}：{value}"), SONG, 11.5)
    rep.page_break()


def abstract(rep, ctx: Ctx, meta: dict) -> None:
    doc = rep.doc
    head = doc.add_paragraph()
    head.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(head.add_run("摘　要"), HEI, 18, bold=True)

    main_best = ctx.best_algo
    r_main_best = ctx.rec(main_best)
    r_ppo, r_sac, r_td3, r_ddpg = (ctx.rec(a) for a in ("ppo", "sac", "td3", "ddpg"))
    gen_rank = ctx.ranking(ctx.gen_env)
    gen_best_algo = gen_rank[0]
    r_gen_best = ctx.rec(gen_best_algo, ctx.gen_env)
    main_rank = ctx.ranking()
    main_worst_algo = main_rank[-1]
    r_main_worst = ctx.rec(main_worst_algo)
    same_order = gen_rank == main_rank
    if same_order:
        order_sentence = "其算法排序与主场景完全一致，说明算法层面的结论具有跨环境一致性"
    else:
        pos = main_rank.index(gen_best_algo) + 1 if gen_best_algo in main_rank else None
        where = f"在主场景排名第 {pos}" if pos else "在主场景中"
        order_sentence = (
            f"其排序为 {' > '.join(configs.ALGO_LABELS[a] for a in gen_rank)}，"
            f"与主场景（{' > '.join(configs.ALGO_LABELS[a] for a in main_rank)}）并不相同——"
            f"{where}的 {configs.ALGO_LABELS[gen_best_algo]} 在对照场景最强，"
            "说明算法表现与环境结构有关，具体机制需更多种子与更大预算验证"
        )

    rep.p(
        "本文以两足行走（Walker2d-v5）与猎豹奔跑（HalfCheetah-v5）两个 MuJoCo 连续控制任务为对象，"
        "在统一的 Gymnasium 接口、统一的评估协议与统一的交互预算下，系统比较了 PPO、SAC、TD3 三种主流"
        "深度强化学习算法，并以 DDPG 作为消融性基线。"
        f"实验共完成 {meta['n_runs']} 次独立训练、{meta['n_steps']:,} 个环境交互步，累计训练算力 {meta['wall_time']}，"
        f"覆盖 3 个随机种子、2 个环境与 {meta['n_ablation_arms']} 组消融配置。",
        size=11.5, line_spacing=1.38, space_after=5,
    )
    def _steps_rec(algo: str):
        rec = ctx.rec(algo)
        return rec.get("steps500", float("nan")), int(rec.get("steps500_hit", 0) or 0), int(rec.get("n", 0) or 0)

    sv, sh, sn = _steps_rec("sac")
    tv, th, tn = _steps_rec("td3")
    pv, ph, pn = _steps_rec("ppo")
    if np.isfinite(pv) and np.isfinite(sv) and sv < pv:
        eff_sentence = (
            f"off-policy 的 SAC/TD3 达到回报 500 的步数少于 PPO（SAC {sv/1000:.0f}k、"
            f"TD3 {tv/1000:.0f}k、PPO {pv/1000:.0f}k；达标种子分别为 {sh}/{sn}、{th}/{tn}、{ph}/{pn}）"
        )
    elif ph == 0 and (sh > 0 or th > 0):
        eff_sentence = (
            f"预算内 PPO 没有种子达到回报 500，而 SAC 为 {sh}/{sn}、TD3 为 {th}/{tn} 个种子达标"
        )
    else:
        eff_sentence = "各算法达到回报 500 的步数与达标种子数见 6.3 节"

    spread = ctx.max_spread()
    if spread:
        s_env, s_algo, s_spread, s_lo, s_hi, s_vals = spread
        s_mean = float(np.mean(s_vals)) if s_vals else float("nan")
        s_rel = s_spread / abs(s_mean) if s_mean else float("nan")
        spread_note = (
            f"本课题中 {configs.ALGO_LABELS[s_algo]} 在 {s_env} 上的种子极差为 {fmt(s_spread)}"
            f"（约为其均值的 {fmt(s_rel, 1)} 倍）"
        )
    else:
        spread_note = "逐种子的极差见附录 C"

    rep.p(
        f"结果表明：（1）在难度较高的双足行走任务上，所有算法在 {ctx.budget_main//1000}k 步预算内都未能学出"
        f"完整周期步态，本文按最终回报给出的排序中，{configs.ALGO_LABELS[main_best]} 最高"
        f"（{fmt(r_main_best['final'])}），{configs.ALGO_LABELS[main_worst_algo]} 最低（{fmt(r_main_worst['final'])}），"
        f"两者比值为 {_fold(r_main_best['final'], r_main_worst['final'])}；"
        f"（2）在难度较低的奔跑任务上，同一批算法在相同量级预算内都能显著提升，"
        f"{configs.ALGO_LABELS[gen_best_algo]} 最优（{fmt(r_gen_best['final'])}），{order_sentence}；"
        f"（3）{eff_sentence}；"
        f"计算效率方面，{ctx.throughput_note()}——"
        "样本成本与算力成本的权衡应成为算法选型的第一原则；"
        f"（4）跨随机种子的方差是连续控制中最需要报告的指标；{spread_note}。",
        size=11.5, line_spacing=1.38, space_after=5,
    )
    abl = ctx.ablation

    def _arm(algo, arm):
        rec = abl.get((algo, arm))
        return rec if rec and rec.get("mean") is not None else None

    highlights = []
    b, v = _arm("ppo", "baseline"), _arm("ppo", "vecnorm")
    if b and v:
        highlights.append(f"为 PPO 引入观测/奖励归一化后最终回报由 {fmt(b['mean'])} 变为 {fmt(v['mean'])}")
    b, v = _arm("ppo", "baseline"), _arm("ppo", "nenv1")
    if b and v:
        highlights.append(f"把并行采样环境数由 8 降为 1 后变为 {fmt(v['mean'])}")
    b, v = _arm("sac", "baseline"), _arm("sac", "noent")
    if b and v:
        highlights.append(f"关闭 SAC 的自动熵调节后变为 {fmt(v['mean'])}（基线 {fmt(b['mean'])}）")
    b, v = _arm("sac", "baseline"), _arm("sac", "lr1e-3")
    if b and v:
        highlights.append(
            f"把 SAC 学习率放大 {ablation_lr_factor():.2f} 倍（3e-4→1e-3）后变为 {fmt(v['mean'])}（基线 {fmt(b['mean'])}）"
        )
    updates_default = ctx.budget_main // (2048 * 8)
    rep.p(
        "消融实验量化了实现细节的边际影响："
        + ("；".join(highlights) if highlights else "详见第 7 章")
        + "。另一方面，TD3 的两项消融（去掉延迟更新、去掉目标策略平滑）在 2 个种子下差异落入了种子噪声范围，"
        "因此本课题不对其方向性下结论，而是把它作为“小样本消融的统计功效不足”的实例记录下来。"
        f"另外，PPO 在默认 rollout 长度（2048×8 环境）下，{ctx.budget_main//1000}k 步预算内只会发生约 {updates_default} 次策略更新——"
        "这一“预算与更新次数失配”问题会让 on-policy 算法被严重低估，本文通过 rollout 长度扫描给出了定量证据。"
        "全部代码、训练日志、图表、策略视频与复现命令随报告交付。",
        size=11.5, line_spacing=1.38, space_after=5,
    )
    para = doc.add_paragraph()
    para.paragraph_format.space_before = Pt(10)
    set_run_font(para.add_run("关键词："), HEI, 12, bold=True)
    set_run_font(para.add_run("深度强化学习；连续控制；MuJoCo；PPO；SAC；TD3；样本效率；算法对比"), SONG, 12)
    rep.page_break()


def toc(rep) -> None:
    head = rep.doc.add_paragraph()
    head.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(head.add_run("目　录"), HEI, 17, bold=True)
    for text, level in TOC_LINES:
        para = rep.doc.add_paragraph()
        para.paragraph_format.line_spacing = 0.96
        para.paragraph_format.space_after = Pt(0)
        if level:
            para.paragraph_format.left_indent = Cm(0.8)
        set_run_font(para.add_run(text), HEI if level == 0 else SONG, 10.8 if level == 0 else 10.4,
                     bold=(level == 0))


def chapter1(rep, ctx: Ctx) -> None:
    rep.new_chapter("引言", page_break_before=True)
    rep.h2("1.1  课题背景与意义")
    rep.p(
        "强化学习研究“智能体如何通过与环境交互来最大化长期回报”。2015 年深度强化学习在 Atari 游戏上"
        "达到人类水平[1]，随后又被成功应用到连续动作的机器人控制中[2]。与监督学习不同，强化学习没有现成"
        "的标签：数据由策略自身采集，奖励往往延迟，策略的微小变化会改变之后看到的数据分布。"
        "这使稳定性、样本效率与超参数敏感性成为工程落地的关键指标，而不是仅仅比较“最终得分”。"
    )
    rep.p(
        "课程设计选择连续控制作为题目，原因有三。第一，工业与机器人场景（机械臂、双足/四足机器人、无人机）"
        "的动作空间本质上是连续高维向量，离散化会带来维数灾难。第二，MuJoCo[3] 提供物理一致、确定性好、"
        "计算廉价的刚体动力学仿真，是学术界公认的连续控制基准，便于与文献结果对照。第三，连续控制恰好能"
        "放大不同算法族的差异：on-policy 与 off-policy 在样本效率、稳定性、并行扩展性上的差别，在同一预算下"
        "会清晰地暴露出来。"
    )

    rep.h2("1.2  研究内容")
    rep.p("本文的任务是：配置一个符合 Gymnasium 规范的强化学习环境，选定一个具有挑战性的场景，"
          "用不少于三种不同的算法完成训练，并对结果做细致、可复现的对比分析。具体地：")
    rep.bullets([
        f"环境配置：搭建 Gymnasium 1.1.1 + MuJoCo 3.17 + Stable-Baselines3 2.6 的 Conda 环境，"
        "解决 MuJoCo 求解器安装、CPU/GPU 调度、无头渲染等工程问题；",
        f"场景选择：主场景为 {ctx.main_env}（两足机器人前向行走），并以 {ctx.gen_env}（猎豹奔跑）作为难度对照；"
        "两者观测维度均为 17、动作维度均为 6，但终止条件与奖励结构不同，构成一组天然的难度梯度；",
        "算法覆盖：PPO（on-policy，信赖域裁剪）、SAC（off-policy，最大熵）、TD3（off-policy，双 Q + 延迟更新 + "
        "目标平滑），并额外训练 DDPG 作为“未加改进”的确定性策略基线；",
        "实验规模：每个（算法, 种子）组合独立训练，3 个随机种子，主实验与对照实验共 "
        f"{ctx.meta['n_main_runs']} 次、消融与补充扫描实验 {ctx.meta['n_extra_runs']} 次，"
        "全部日志与模型随报告交付。",
    ])

    rep.h2("1.3  主要工作与贡献")
    rep.bullets([
        "搭建了完整、可复现、可断点续跑的强化学习实验框架：自定义评估回调、固定种子评估协议、并行调度器、"
        "自动出图与报告生成；",
        "在同一实现与同一评估协议下完成四算法、双环境、多种子、多消融的系统性对比，给出带 95% t 区间的定量结论；",
        "把“样本效率—计算成本—稳定性”放在同一个坐标系里度量，指出仅用“最终回报”选算法容易导致错误决策；",
        "通过消融实验量化实现细节（归一化、并行采样、学习率、熵调节、延迟更新、目标平滑）的边际贡献，"
        "给出可直接复用的工程经验。",
    ])


def chapter2(rep, ctx: Ctx, meta: dict) -> None:
    rep.new_chapter("强化学习与实验环境基础")
    rep.h2("2.1  马尔可夫决策过程")
    rep.p(
        "强化学习问题通常建模为马尔可夫决策过程（MDP）五元组 (S, A, P, R, γ)：状态空间 S、动作空间 A、"
        "转移概率 P(s′|s,a)、奖励函数 R(s,a) 与折扣因子 γ ∈ [0,1)。智能体按策略 π(a|s) 选择动作，"
        "目标是最大化期望折扣回报："
    )
    rep.equation(r"J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T} \gamma^{t} r_t\right]")
    rep.p(
        "在连续控制中 A ⊆ R^d 是连续向量，策略通常建模为参数化高斯分布 π_θ(a|s) = N(μ_θ(s), σ_θ(s))，"
        "或确定性映射 a = μ_θ(s) 加显式探索噪声。本文用到的四个算法都属于 actor-critic 族："
        "同时学习策略（actor）与价值函数（critic），差异在于如何估计优势、如何利用数据、如何抑制估计偏差。"
    )

    rep.h2("2.2  Gymnasium 接口规范")
    rep.p(
        "实验环境遵循 Gymnasium[4] 的接口：reset() 返回 (obs, info)，step(a) 返回 "
        "(obs, reward, terminated, truncated, info)。其中 terminated 表示 MDP 意义上的终止（例如机器人摔倒），"
        "truncated 表示时间上限截断（例如到达 1000 步）。正确区分二者对自举至关重要：截断时不应把 "
        "V(s_{t+1}) 置零，否则价值估计会产生系统性偏差。本文在实现中对两类终止分开处理，"
        "这也是 Gymnasium 相较于旧版 Gym 的净收益之一。"
    )
    rep.p(
        f"环境通过向量化封装支持并行采样：on-policy 的 PPO 使用 {configs.ALGO_HPARAMS['ppo']['n_envs']} 个并行环境"
        f"构成 n_steps×{configs.ALGO_HPARAMS['ppo']['n_envs']} 的 rollout 批次（主实验 n_steps={configs.ALGO_HPARAMS['ppo']['n_steps']}）；"
        "off-policy 算法使用单一环境配合 10^4 步随机预热，因为其样本来自回放池而不是当前轨迹。"
    )

    rep.h2("2.3  实验平台与软件栈")
    rep.p(f"实验在 {meta['hardware']} 上完成，主要软件版本如下表。所有依赖固定版本以保证可复现。")
    rep.table(
        ["组件", "版本", "作用"],
        [["Python", "3.10.16", "运行时"],
         ["Gymnasium", "1.1.1", "环境接口与向量化"],
         ["MuJoCo", "3.17.0", "刚体动力学物理引擎"],
         ["Stable-Baselines3", "2.6.0", "PPO / SAC / TD3 / DDPG 参考实现"],
         ["PyTorch", "2.6.0 + cu126", "神经网络与自动微分"],
         ["NumPy / pandas / Matplotlib", "1.25 / 2.2 / 3.10", "数值计算、日志汇总、绘图"],
         ["python-docx / LibreOffice", "1.2 / 7.x", "报告生成与 PDF 转换"]],
        "实验软件栈",
        col_widths=[5.0, 4.2, 6.5],
    )


def chapter3(rep, ctx: Ctx) -> None:
    rep.new_chapter("场景建模与难度分析")
    rep.h2("3.1  为什么选择 MuJoCo 连续控制")
    rep.p(
        "本课题最初考虑 LunarLander（离散）与 BipedalWalker（Box2D）两个场景，最终选择 MuJoCo 连续控制，"
        "原因有三：其一，MuJoCo 的接触模型与求解器更稳定，物理噪声小，同一种子的结果可复现，适合做算法对比；"
        "其二，动作维度高（本课题为 6 维连续向量），能真正体现连续控制算法之间的差异；"
        "其三，它是 SAC[6]、TD3[7] 等算法的原始评测基准，结论可以与文献直接对照。"
    )
    rep.p(
        "工程上还有一个现实原因：Windows 平台下 Box2D 依赖 swig 与 C++ 编译工具链，安装成本高；"
        "而 MuJoCo 自 2.1 版本起开源，提供纯二进制 wheel，pip 安装即可，稳定性更好（本课题实测安装耗时 < 1 分钟）。"
    )
    rep.figure(ctx.fig("env_frames"), f"{ctx.main_env} 的动力学仿真画面（同一回合的不同时刻）", 15.5)

    rep.h2("3.2  Walker2d-v5 环境建模")
    rep.p(
        "Walker2d-v5 是二维平面上的两足机器人（躯干 + 双腿，共 6 个受控关节）。观测为 17 维向量："
        "躯干水平位置、躯干高度、躯干角度，以及左右大腿/小腿/脚共 6 个关节角及其角速度；"
        "动作为 6 维连续力矩，取值范围 [-1, 1]。每个时间步的奖励由三部分构成："
    )
    rep.equation(r"r_t = v_x + \mathbb{1}_{\mathrm{healthy}} - 10^{-3}\,|a_t|^{2}")
    rep.p(
        "即前向速度奖励（权重 1.0）、存活奖励（健康时每步 +1.0）与控制代价（权重 10⁻³）。"
        "若躯干高度超出 [0.8, 2.0] 或躯干角度超出 [-1.0, 1.0] 弧度，判定为摔倒（terminated）；"
        "每个回合最多 1000 步（truncated）。"
    )
    rep.p(
        "这个奖励结构有一个容易被忽略的性质：原地站立不动也能获得约 1000 分的存活奖励。"
        "因此“回报高”并不等价于“会走路”，必须同时检查前向速度与存活率。本文在评估中同时记录平均回合长度、"
        "平均前向速度与奖励的三项分解，正是为了避免被单一指标误导（见 6.6 节）。"
    )

    rep.h2("3.3  HalfCheetah-v5 环境建模")
    rep.p(
        "HalfCheetah-v5 是二维平面上的“半只猎豹”（躯干 + 大腿 + 小腿 + 足，共 6 个受控关节），"
        "观测同样为 17 维，动作为 6 维连续力矩。其奖励只包含前向速度与控制代价，且没有摔倒终止条件："
        "机器人即使翻倒也会继续被推进，回合总是跑满 1000 步。因此其回报可以在 [0, 10000+] 的大范围内连续变化，"
        "能更敏感地反映策略优劣，常被用作“算法能否有效利用数据”的放大镜；相反，Walker2d 的回报被生存项主导，"
        "更适合作为“算法能否处理脆弱平衡控制”的试金石。"
    )
    rep.table(
        ["项目", f"{ctx.main_env}（主场景）", f"{ctx.gen_env}（对照）"],
        [["机器人结构", "躯干 + 双腿（6 关节）", "躯干 + 双腿 + 双足（6 关节）"],
         ["观测维度", "17", "17"],
         ["动作维度", "6（连续力矩，[-1,1]）", "6（连续力矩，[-1,1]）"],
         ["奖励组成", "前向速度 + 存活 + 控制代价", "前向速度 + 控制代价"],
         ["终止条件", "摔倒即终止（脆弱平衡）", "无终止，跑满 1000 步"],
         ["典型回报区间", "≈ 100–4000", "≈ 0–12000"],
         ["难度定位", "高（易陷入“原地站立”局部最优）", "中（奖励梯度密集，易优化）"]],
        "两个连续控制环境的规格对比",
        col_widths=[3.4, 6.2, 6.2],
    )

    rep.h2("3.4  场景挑战性分析")
    rep.p("Walker2d 的挑战体现在四个层面，它们共同构成本课题“有挑战的场景”这一要求的实质内容：")
    rep.bullets([
        "高维连续动作：6 个关节需要协同产生周期性的支撑—摆动相，任何关节的相位偏差都会通过接触动力学放大；",
        "稀疏的成功信号：存活奖励在站立时即可获得，策略极易收敛到“原地不动”的局部最优；"
        "要突破这一局部最优，探索噪声必须大到足以打破平衡，又不能大到直接摔倒；",
        "脆弱的终止条件：躯干高度或角度一旦越界即终止，回报曲线会出现由“摔倒早晚”主导的剧烈抖动；",
        "长时程信用分配：一次成功行走需要数百步的连续协调，而摔倒只发生在某一步，奖励的信噪比很低，"
        "这正是 off-policy 算法（可重复利用历史经验）相对占优的根本原因。",
    ])
    rep.p(
        f"为量化这种难度，本文故意选取了同一观测/动作维度、但奖励结构与终止条件不同的 {ctx.gen_env} 作为对照。"
        "两者的对比可以回答一个具体问题：同一批算法、同一量级预算，性能差异究竟来自算法本身，还是来自任务的奖励地形。"
    )


def chapter4(rep, ctx: Ctx) -> None:
    rep.new_chapter("算法原理")
    rep.p(
        "本章简述四种算法的核心思想与关键公式。四者都属于 actor-critic 范式，区别在于"
        "（i）数据能否重复使用，（ii）如何估计优势/价值，（iii）如何抑制 Q 值高估。"
    )
    rep.figure(ctx.fig("algo_diagram"),
               "三种算法的学习闭环示意（PPO 每批数据只用一次；SAC/TD3 把经验存入回放池反复利用）", 16.0)

    rep.h2("4.1  PPO（Proximal Policy Optimization）")
    rep.p(
        "PPO[5] 属于 on-policy 策略梯度方法。它用当前策略采样一批轨迹、计算优势函数，"
        "再通过“裁剪”的重要性采样比来限制策略更新幅度，在实现简单与训练稳定之间取得平衡。"
        "策略梯度的基本形式为："
    )
    rep.equation(r"\nabla_\theta J(\theta) = \mathbb{E}_{t}\left[\nabla_\theta \log \pi_\theta(a_t|s_t)\, \hat{A}_t\right]")
    rep.p("优势估计采用广义优势估计（GAE）[9]，在偏差与方差之间用 λ 折中：")
    rep.equation(r"\hat{A}_t^{\mathrm{GAE}} = \sum_{l=0}^{\infty}(\gamma\lambda)^{l}\,\delta_{t+l},\quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)")
    rep.p("最终优化的裁剪目标函数为：")
    rep.equation(r"L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(\rho_t(\theta)\hat{A}_t,\ \mathrm{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]")
    rep.p(
        f"其中 ρ_t(θ) 是新策略与旧策略在同一动作上的概率比，裁剪项保证单次更新不会偏离旧策略太远，"
        "这是 PPO 相比原始策略梯度和 TRPO 更易实现、更抗超参数的原因。"
        f"本课题中 PPO 每轮采样 {configs.ALGO_HPARAMS['ppo']['n_steps']}×{configs.ALGO_HPARAMS['ppo']['n_envs']} = "
        f"{configs.ALGO_HPARAMS['ppo']['n_steps']*configs.ALGO_HPARAMS['ppo']['n_envs']:,} 步，"
        "随后做 10 个 epoch 的小批量更新，更新完成后这批数据即被丢弃——这正是它与 off-policy 算法在样本效率上"
        "拉开差距的根本原因。"
    )

    rep.h2("4.2  SAC（Soft Actor-Critic）")
    rep.p(
        "SAC[6] 是 off-policy 的最大熵算法，在最大化回报的同时最大化策略熵，使策略在“收益高”与“保持随机性”"
        "之间取得平衡，从而获得更好的探索与更强的鲁棒性。其软 Q 学习损失为："
    )
    rep.equation(r"J_Q(\phi) = \mathbb{E}_{(s,a)\sim\mathcal{D}}\left[\left(Q_\phi(s,a) - \left(r + \gamma\,\mathbb{E}_{a'\sim\pi_\theta}\left[Q_{\bar\phi}(s',a') - \alpha \log \pi_\theta(a'|s')\right]\right)\right)^{2}\right]")
    rep.p("策略通过重参数化技巧最小化如下目标（等价于最大化 Q 与熵之和）：")
    rep.equation(r"J_\pi(\theta) = \mathbb{E}_{s\sim\mathcal{D},\,\epsilon\sim\mathcal{N}}\left[\alpha \log \pi_\theta(a_\theta(s,\epsilon)|s) - Q_\phi(s,a_\theta(s,\epsilon))\right]")
    rep.p("温度系数 α 不必手工调：SAC 把它作为可学习参数，通过约束平均熵不低于目标熵 H̄ 自动调节：")
    rep.equation(r"J(\alpha) = \mathbb{E}_{a\sim\pi_\theta}\left[-\alpha\left(\log\pi_\theta(a|s) + \bar{H}\right)\right]")
    rep.p(
        "SAC 用双 Q 网络取较小值抑制高估，目标网络以 Polyak 平均缓慢跟随。由于数据来自容量 3×10⁵ 的回放池，"
        "每一步环境交互理论上都能被复用多次，这是它在样本效率上通常领先 PPO 的原因；代价是每一步都要做一次"
        "梯度更新——换句话说，“样本便宜、算力昂贵”。"
    )

    rep.h2("4.3  TD3（Twin Delayed DDPG）")
    rep.p("TD3[7] 针对 DDPG 的 Q 值高估问题提出三项改进。第一，双 Q 网络取最小值作为自举目标：")
    rep.equation(r"y = r + \gamma \min_{i=1,2} Q_{\bar\phi_i}\left(s', \bar{\pi}_\theta(s') + \bar{\epsilon}\right),\quad \bar{\epsilon} \sim \mathrm{clip}(\mathcal{N}(0,\sigma), -c, c)")
    rep.p(
        "第二，目标策略平滑：在目标动作上叠加截断噪声，使 Q 函数在动作维度上更平滑，避免策略利用 Q 的尖峰伪最优；"
        "第三，延迟更新：critic 每更新 d=2 次，actor 才更新一次，降低策略与价值估计互相追逐造成的不稳定。"
        "三者组合使 TD3 在连续控制基准上显著优于 DDPG，且不需要随机策略，在确定性控制任务上往往收敛更快。"
    )

    rep.h2("4.4  DDPG（基线）")
    rep.p(
        "DDPG[2] 是确定性 actor-critic 的开创性工作：actor 输出确定性动作，critic 用单 Q 网络估计价值，"
        "目标网络以软更新跟随。它没有双 Q、没有目标平滑、也没有延迟更新，因此在连续控制中普遍存在 Q 值高估与"
        "训练崩溃的问题。本文把它作为“未加改进”的基线，用来验证 TD3 三项改进的实际收益。"
    )

    rep.h2("4.5  四种算法的结构性差异")
    rep.table(
        ["维度", "PPO", "SAC", "TD3", "DDPG"],
        [["数据使用", "on-policy，用后即弃", "off-policy，回放池复用", "off-policy，回放池复用", "off-policy，回放池复用"],
         ["策略形式", "随机（高斯）", "随机（高斯 + 重参数化）", "确定性 + 噪声", "确定性 + 噪声"],
         ["价值估计", "critic 价值 V(s)", "双 Q 取小 + 熵项", "双 Q 取小", "单 Q"],
         ["关键机制", "重要性比裁剪、GAE", "最大熵、自动温度", "延迟更新、目标平滑", "目标网络软更新"],
         ["样本效率", "低", "高", "高", "中"],
         ["稳定性", "高（对超参不敏感）", "中高", "中", "低"],
         ["并行扩展性", "好（多环境天然并行）", "差（单环境 + 回放池）", "差", "差"]],
        "四种算法的结构性差异",
        col_widths=[3.0, 3.6, 3.7, 3.5, 2.6],
        font_size=8.5,
    )


def chapter5(rep, ctx: Ctx, meta: dict) -> None:
    rep.new_chapter("实验设计与可复现性")
    rep.h2("5.1  环境配置")
    rep.p(
        "工程上，本文把“环境配置”拆成三个可验证的层次：依赖层（固定版本的 Conda 环境）、接口层"
        "（Gymnasium 规范 + 向量化封装 + 固定种子）、实验层（可断点续跑的并行调度器）。"
        "依赖通过 requirements.txt 固定；接口层把环境构造、评估与日志统一到一个模块，保证不同算法面对完全相同的"
        "环境与评估逻辑；实验层把每次训练作为独立子进程，产物写入独立目录，失败可单独重跑。"
    )
    rep.p(
        "随机性控制是本课题的关键工程点。每次训练同时固定 PyTorch 种子、NumPy 种子与环境种子；"
        "向量化环境中第 i 个子环境的种子为 seed+i，避免多个子环境产生相同的初始状态。"
        f"评估使用与训练完全独立的固定种子序列（{configs.EVAL_SEEDS[0]}–{configs.EVAL_SEEDS[-1]}），"
        "因此不同算法、不同训练种子的评估曲线可以直接比较。"
    )

    rep.h2("5.2  超参数设置")
    rep.p(
        "为保证对比公平，超参数采用各算法在 MuJoCo 基准上的文献/社区标准配置（Stable-Baselines3 Zoo 与原始论文），"
        "并固定为下表。除 7.3、7.4 两节有针对性的扫描之外，未做逐算法的大规模调参，"
        "这一取舍在 8.3 节作为局限讨论。"
    )
    hp = configs.ALGO_HPARAMS
    rows = []
    for name, key in (("学习率", "learning_rate"), ("折扣因子 γ", "gamma"), ("批大小", "batch_size")):
        rows.append([name] + [str(hp[a].get(key, "—")) for a in ("ppo", "sac", "td3", "ddpg")])
    rows.append(["rollout 长度", str(hp["ppo"]["n_steps"]), "—", "—", "—"])
    rows.append(["并行环境数"] + [str(hp[a]["n_envs"]) for a in ("ppo", "sac", "td3", "ddpg")])
    rows.append(["样本预热步数", "—"] + [f"{hp[a]['learning_starts']:,}" for a in ("sac", "td3", "ddpg")])
    rows.append(["回放池容量", "—"] + [f"{hp[a]['buffer_size']:,}" for a in ("sac", "td3", "ddpg")])
    rows.append(["梯度更新", "10 epoch × batch 64", "每步 1 次", "每步 1 次", "每步 1 次"])
    rows.append(["软更新系数 τ", "—"] + [str(hp[a]["tau"]) for a in ("sac", "td3", "ddpg")])
    rows.append(["策略网络", "64-64", "256-256", "256-256", "256-256"])
    rows.append(["熵系数 α", str(hp["ppo"]["ent_coef"]), "自动调节", "—", "—"])
    rows.append(["专有超参", "—", "target_update=1", "delay=2, σ=0.2, c=0.5", "—"])
    rep.table(["超参数", "PPO", "SAC", "TD3", "DDPG"], rows, "四种算法的主要超参数",
              col_widths=[3.2, 3.4, 3.6, 4.0, 2.9], font_size=8.5)
    updates_default = ctx.budget_main // (2048 * configs.ALGO_HPARAMS["ppo"]["n_envs"])
    updates_main = ctx.budget_main // (
        configs.ALGO_HPARAMS["ppo"]["n_steps"] * configs.ALGO_HPARAMS["ppo"]["n_envs"]
    )
    rep.p(
        "唯一的例外是 PPO 的 rollout 长度：为百万步预算设计的默认值 n_steps=2048 在本文的 "
        f"{ctx.budget_main//1000}k 步预算下只能产生约 {updates_default} 次策略更新，会把 on-policy 算法系统性低估。"
        "7.3 节用一组专门的扫描实验证明了这一点，"
        f"因此主实验采用与预算匹配的 n_steps={configs.ALGO_HPARAMS['ppo']['n_steps']}（约 {updates_main} 次更新）。"
        "这一处理对所有算法一视同仁："
        "每个算法都用“在与预算匹配的合理配置下”运行，而不是机械照搬默认值。"
    )

    rep.h2("5.3  评估协议")
    rep.p(
        "训练过程中的中期评估与训练结束后的最终评估使用同一套协议：确定性动作选择（随机策略取分布均值，"
        f"确定性策略直接取 actor 输出）、固定回合种子、每 {configs.EVAL_FREQ:,} 步做一次 "
        f"{configs.N_EVAL_EPISODES} 回合的中期评估；训练结束后再用 {configs.FINAL_EVAL_EPISODES} 个固定种子"
        "做一次最终评估，计算均值、标准差、中位数、最小/最大值、平均回合长度与奖励分解。"
        "所有数字均来自这份统一协议，不存在“挑最好的一次评估”的情况。"
    )
    rep.table(
        ["项目", "设置"],
        [["中期评估频率", f"每 {configs.EVAL_FREQ:,} 个交互步"],
         ["中期评估回合数", f"{configs.N_EVAL_EPISODES}（种子 {configs.EVAL_SEEDS[0]}–{configs.EVAL_SEEDS[configs.N_EVAL_EPISODES-1]}）"],
         ["最终评估回合数", f"{configs.FINAL_EVAL_EPISODES}（种子 {configs.EVAL_SEEDS[0]}–{configs.EVAL_SEEDS[-1]}）"],
         ["动作选择", "确定性（不注入噪声）"],
         ["播种方式", "环境与模型同时固定种子，子环境按 seed+i 派生"],
         ["训练预算", f"主场景 {ctx.budget_main:,} 步；对照场景 {ctx.budget_gen:,} 步"]],
        "统一的评估协议",
        col_widths=[4.0, 11.0],
    )

    rep.h2("5.4  计算资源与并行调度")
    probe = load_probe()
    rep.p(
        "设备选择由一个 4×2 探针决定：每个算法在 Walker2d-v5 上用 20k 步、eval-freq 10k 各跑一次单进程 CPU 与 CUDA，"
        "直接读取 run_meta.json 中的 train_seconds 与 steps_per_second。探针产物保留在 results/_probe/，"
        "其中的 run_meta.json 可独立复算本节数字，因此这是一份可复核的吞吐基准。"
    )
    if probe:
        by = {(row["algo"], row["device"]): row for row in probe}
        rows = []
        slower = []
        for algo in configs.ALGO_ORDER:
            cpu, cuda = by.get((algo, "cpu")), by.get((algo, "cuda"))
            rows.append([
                configs.ALGO_LABELS[algo],
                fmt(cpu["train_seconds"]) if cpu else "—",
                fmt(cpu["steps_per_second"]) if cpu else "—",
                fmt(cuda["train_seconds"]) if cuda else "—",
                fmt(cuda["steps_per_second"]) if cuda else "—",
                ctx.device(algo),
            ])
            if cpu and cuda and cpu["steps_per_second"] > 0:
                delta = cuda["steps_per_second"] / cpu["steps_per_second"] - 1.0
                if delta < -0.20:
                    slower.append((algo, delta))
        rep.table(
            ["算法", "CPU 20k 用时(秒)", "CPU 吞吐(步/秒)", "CUDA 20k 用时(秒)", "CUDA 吞吐(步/秒)", "全量采用"],
            rows,
            "设备探针实测（Walker2d-v5，20k 步，单进程；数据在 results/_probe/）",
            col_widths=[1.9, 3.1, 3.0, 3.3, 3.1, 1.9],
            font_size=8.3,
        )
        if slower:
            rule = (
                "按“CUDA 吞吐比 CPU 低 20% 以上则改用 CPU”的规则，"
                + "、".join(f"{configs.ALGO_LABELS[a]}（{d*100:+.0f}%）" for a, d in slower)
                + " 的全量训练使用 CPU；其余算法按“优先 GPU”的原则使用 CUDA。"
            )
        else:
            rule = "所有算法在 CUDA 与 CPU 上的吞吐差距都不超过 20%，按“优先 GPU”的原则统一使用 CUDA。"
        rep.p(rule + "下表的“训练设备”列是每个算法全量 run 的 run_meta.json 实际记录值，与探针结论一致。")
    rows = []
    for algo in configs.ALGO_ORDER:
        rec = ctx.rec(algo)
        if not rec:
            continue
        rows.append([configs.ALGO_LABELS[algo], rec.get("device", "—"),
                     fmt(rec["fps"], 1), fmt(rec["time"] / 60, 1)])
    rep.table(
        ["算法", "训练设备", "并行调度实测吞吐（步/秒）", "训练时长均值（分）"],
        rows,
        "全量 run 的并行调度吞吐（由每个 run_meta.json 复算）",
        col_widths=[3.0, 3.0, 6.4, 5.0],
    )
    rep.p(
        f"整个课题共完成 {meta['n_runs']} 次训练、{meta['n_steps']:,} 个环境交互步，"
        f"累计训练算力约 {meta['wall_time']}（按单进程累计）。"
        f"{ctx.throughput_note()}。"
        "所有训练均可复现（固定种子），也可从断点继续。"
    )

    rep.h2("5.5  评价指标")
    rep.p("单一“最终回报”不足以刻画算法优劣，本文同时报告五类指标：")
    rep.bullets([
        "最终回报：训练结束后 20 个固定回合的平均回报（越高越好）；",
        "样本效率：学习曲线下面积（AUC）与达到指定回报阈值所需交互步数（越低越好）；",
        "稳定性：同算法不同随机种子的标准差、变异系数与是否出现训练崩溃；",
        "计算成本：单位墙钟时间内完成的交互步数，用于“等时间”对比；",
        "行为合理性：平均回合长度、平均前向速度、存活率与奖励分解，用于识别“站着不动”式伪高分。",
    ])
