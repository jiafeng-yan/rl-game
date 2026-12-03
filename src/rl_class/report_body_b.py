"""Report sections: results, ablations, discussion, conclusion, references, appendices."""

from __future__ import annotations

import numpy as np

from rl_class import configs
from rl_class.report_data import (
    Ctx,
    ablation_lr_factor,
    ablation_seed_range,
    max_single_eval,
    mid_eval_series,
    steps_per_seed,
)
from rl_class.report_style import fmt, fmt_pm, pct
from rl_class.run_experiments import build_jobs

L = configs.ALGO_LABELS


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


def _finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def chapter6(rep, ctx: Ctx) -> None:
    main, gen = ctx.main_env, ctx.gen_env
    r_ppo, r_sac, r_td3, r_ddpg = (ctx.rec(a) for a in ("ppo", "sac", "td3", "ddpg"))
    rank = ctx.ranking()
    best = rank[0]

    rep.new_chapter("实验结果与分析")
    rep.p(
        f"本章报告主实验（{main}，每算法 3 个种子，预算 {ctx.budget_main:,} 步）与对照实验"
        f"（{gen}，每算法 3 个种子，预算 {ctx.budget_gen:,} 步）的结果。所有曲线都是确定性评估曲线，"
        "阴影是种子均值的 95% t 区间（n=3），细线为单个种子的曲线，菱形为训练结束后的 20 回合终评"
        "（横坐标为实际结束步数）。"
    )

    # ---------------- 6.1 ----------------
    rep.h2("6.1  学习曲线")
    rep.figure(ctx.fig("curves_main"), f"{main} 上四种算法的学习曲线（细线为单个种子）", 15.5)
    coverage = "；".join(
        f"{L[a]} 0–{ctx.rec(a).get('curve_end_timestep', float('nan'))/1000:.0f}k 步"
        for a in configs.ALGO_ORDER if ctx.rec(a) and _finite(ctx.rec(a).get("curve_end_timestep"))
    )
    td3_peak = max_single_eval(ctx.summary, main, "td3")
    off_mean = (r_sac["final"] + r_td3["final"]) / 2
    rep.p(
        f"在 {main} 上，SAC 与 TD3 的终评均值分别为 {fmt(r_sac['final'])} 与 {fmt(r_td3['final'])}，"
        f"PPO 为 {fmt(r_ppo['final'])}，DDPG 为 {fmt(r_ddpg['final'])}；"
        f"到 {ctx.budget_main//1000}k 步时，SAC/TD3 的平均终评对 PPO 的比值为 {_fold(off_mean, r_ppo['final'])}。"
        f"值得注意的是 {L['td3'] if r_td3['final_std'] >= r_sac['final_std'] else L['sac']} 的种子间标准差更大"
        f"（TD3 {fmt(r_td3['final_std'])}、SAC {fmt(r_sac['final_std'])}）；"
        f"TD3 逐种子的中期峰值均值为 {fmt(r_td3['best'])}，"
        + (
            f"单次 5 回合评估的最高值出现在 seed{td3_peak[2]} 的 {td3_peak[1]/1000:.0f}k 步（{fmt(td3_peak[0])}），"
            if td3_peak else "单次评估的峰值见附录 C，"
        )
        + "该峰值是单次 5 回合评估，不能替代均值作为代表性能。"
        f"各算法的中期评估覆盖区间为：{coverage}；终评菱形按其真实结束步数绘制，未做右侧延展。"
    )
    rep.p(
        "一个容易误读的现象是曲线整体偏低。这与 Walker2d 的奖励结构有关：摔倒后回合提前结束，"
        "而回报主要由“存活步数 × 存活奖励 + 前向速度”构成，因此回报 500 大致对应“能站住约 500 步”，"
        "并不等于“学会了走路”。6.6 节会结合回合长度与前向速度给出更准确的判断。"
    )

    # ---------------- 6.2 ----------------
    rep.h2("6.2  最终性能")
    rep.figure(ctx.fig("final_main"), f"{main} 最终性能（柱为种子均值 ± 标准差，点为单次运行）", 14.5)
    rows = []
    for algo in configs.ALGO_ORDER:
        rec = ctx.rec(algo)
        if not rec:
            continue
        rows.append([L[algo], fmt_pm(rec["final"], rec["final_std"]), fmt(rec["best"]),
                     fmt_pm(rec["auc"], rec["auc_std"]), fmt(rec["length"], 0),
                     fmt(rec["time"] / 60), fmt(rec["fps"])])
    rep.table(["算法", "最终回报", "中期峰值均值（逐种子）", "曲线 AUC", "平均回合长度", "训练时长(分)", "吞吐(步/秒)"],
              rows, f"{main} 最终结果（3 个种子）",
              col_widths=[2.1, 3.4, 3.4, 2.6, 2.9, 2.4, 2.4], font_size=8.3)
    order_text = " > ".join(L[a] for a in rank)
    p_sac = ctx.paired("sac", "ppo")
    p_td3 = ctx.paired("td3", "ppo")
    peak = td3_peak or max_single_eval(ctx.summary, main, "td3")
    rep.p(
        f"按最终回报排序为：{order_text}。"
        f"SAC（{fmt(r_sac['final'])}）与 TD3（{fmt(r_td3['final'])}）的均值差为描述性结果；"
        f"n={len(p_sac['seeds'])} 的配对 t 检验 p={p_sac['p']:.3f}（SAC vs PPO）与 "
        f"p={p_td3['p']:.3f}（TD3 vs PPO），鉴于 n=3 的统计功效极低，本文只作描述性差异报告，"
        "不作“显著优于”的显著性断言。"
        f"DDPG（{fmt(r_ddpg['final'])}）与 TD3 的比值/差为 {_fold(r_td3['final'], r_ddpg['final'])}，"
        "这一差距的量级可与种子波动对照阅读，作为双 Q + 延迟更新 + 目标平滑联合作用的描述性证据。"
        + (
            f"表中“中期峰值均值”是各种子训练中期 5 回合评估峰值的平均；原始单次最高为 "
            f"TD3 seed{peak[2]} 的 {fmt(peak[0])}（{peak[1]/1000:.0f}k 步），"
            if peak else "表中“中期峰值均值”是各种子训练中期 5 回合评估峰值的平均；"
        )
        + "它是单次 5 回合评估，不应替代均值作为代表性能。"
        "需要注意，AUC 的排序通常与最终回报一致，但当某算法“起步快、后程平”时两者会分叉，"
        "这也是把两个指标并列报告的原因。"
    )

    # ---------------- 6.3 ----------------
    rep.h2("6.3  样本效率")
    rep.figure(ctx.fig("sample_eff_main"), f"{main} 达到指定回报阈值所需的交互步数", 15.0)
    sac_steps = r_sac.get("steps500", np.nan)
    td3_steps = r_td3.get("steps500", np.nan)
    ppo_steps = r_ppo.get("steps500", np.nan)

    def _steps_text(rec) -> str:
        hit, n = int(rec.get("steps500_hit", 0) or 0), int(rec.get("n", 0) or 0)
        value = rec.get("steps500", np.nan)
        if _finite(value):
            return f"约 {fmt(value/1000, 0)}k 步（{hit}/{n} 个种子达到）"
        return f"在整个预算内未达到（{hit}/{n} 个种子）"

    def _seed_steps_text(algo: str) -> str:
        vals = steps_per_seed(ctx.summary, main, algo, 500)
        reached = {s: v for s, v in vals.items() if v is not None}
        if not reached:
            return f"{L[algo]} 全部种子未达到"
        body = "、".join(f"seed{s} {v/1000:.0f}k" for s, v in sorted(reached.items()))
        missing = len(vals) - len(reached)
        return f"{L[algo]} 在 {body}" + (f"，另 {missing} 个种子未达到" if missing else "")

    rep.p(
        "以“达到回报 500 所需交互步数”衡量："
        f"SAC {_steps_text(r_sac)}，"
        f"TD3 {_steps_text(r_td3)}，"
        f"PPO {_steps_text(r_ppo)}。"
        "表中阈值均值只对达标种子取平均，分母是达标种子数而不是全部种子；逐种子的达标步数为："
        + "；".join(_seed_steps_text(a) for a in ("sac", "td3", "ppo"))
        + "。因此不能把均值当作“所有种子都会在该步数达标”的保证。"
        "off-policy 算法的优势来自数据复用：SAC/TD3 每采集一步就做一次梯度更新，同一条经验会在后续训练中被"
        "反复采样；PPO 则在一批数据上做有限次更新后即丢弃。"
    )
    rep.p(
        "但这一优势并非没有代价。" + ctx.throughput_note() + "。"
        "在设备可比的范围内，PPO 单位墙钟时间里能采集更多交互步；若仿真成本极低（如本课题的 MuJoCo），"
        "算力往往比样本更稀缺；若采样来自真实机器人（单步成本以秒计），样本效率占优的 SAC/TD3 才是正确选择。"
        "这一权衡是本文最想强调的工程结论。"
    )

    # ---------------- 6.4 ----------------
    rep.h2("6.4  稳定性与方差")
    rep.figure(ctx.fig("per_seed_main"),
               f"{main} 各随机种子的独立学习曲线（同一算法内的差异即训练不稳定性）", 15.5)
    cv = {}
    for algo in configs.ALGO_ORDER:
        rec = ctx.rec(algo)
        if rec and rec["final"]:
            cv[algo] = rec["final_std"] / abs(rec["final"])
    widest_cv = ctx.widest_cv()
    narrowest = min(cv, key=cv.get) if cv else None
    dip_text = ""
    if widest_cv and main:
        w_algo = widest_cv[0]
        series = mid_eval_series(ctx.summary, main, w_algo)
        points = [(v, t, s) for s, pts in series.items() for t, v in pts]
        if points:
            low_v, low_t, low_s = min(points)
            last_t, last_v = series[low_s][-1]
            if low_v < last_v:
                dip_text = (
                    f"{L[w_algo]} seed{low_s} 在 {low_t/1000:.0f}k 步的 5 回合评估最低到 {fmt(low_v)}，"
                    f"到 {last_t/1000:.0f}k 步回到 {fmt(last_v)}，说明该低谷是暂时回撤而非永久失效"
                    "（仍需更多种子验证）。"
                )
    rep.p(
        "连续控制中最值得警惕的不是均值低，而是方差大。以变异系数（标准差/均值）衡量，"
        + "，".join(f"{L[a]} 为 {fmt(cv[a]*100, 0)}%" for a in cv)
        + "。"
        + (f"其中 {L[widest_cv[0]]} 的变异系数最大（{fmt(widest_cv[1]*100, 0)}%），" if widest_cv else "")
        + (f"{L[narrowest]} 的最小（{fmt(cv[narrowest]*100, 0)}%）。" if narrowest else "")
        + dip_text
        + ("这一形态与文献中“确定性策略 + 单 Q 网络”在高估问题下的失败模式一致，只能作为候选解释；"
           if widest_cv and widest_cv[0] == "ddpg" else "")
        + (f"{L[narrowest]} 的方差最小，与最大熵正则带来的平滑性一致。"
           if narrowest == "sac" else "")
    )
    spread = {a: (max(ctx.rec(a)["final_vals"]) - min(ctx.rec(a)["final_vals"])) for a in cv if ctx.rec(a)["final_vals"]}
    if spread:
        widest = max(spread, key=spread.get)
        rep.p(
            f"若只看“最好的一次运行”，{L[widest]} 的表现会显得非常亮眼（"
            f"{fmt(max(ctx.rec(widest)['final_vals']))}）；但它的最差种子只有 "
            f"{fmt(min(ctx.rec(widest)['final_vals']))}，极差达 {fmt(spread[widest])}。"
            "这正是文献[10]所强调的“深度强化学习结果对随机种子高度敏感”，也是本文坚持在每个配置上跑 3 个种子"
            "并报告均值±标准差的原因。"
        )

    # ---------------- 6.5 ----------------
    rep.h2("6.5  等墙钟时间对比与计算成本")
    rep.figure(ctx.fig("time_main"), f"{main} 等墙钟时间对比（横轴为本机实测训练时间）", 15.0)
    rep.figure(ctx.fig("compute"), "各算法的训练吞吐（并行调度下的实测值）", 13.5)
    groups = ctx.same_device_groups()
    dev_desc = "；".join(
        f"{dev}：{'、'.join(L[a] for a in algos)}" for dev, algos in groups.items()
    )
    rep.p(
        f"把横轴换成墙钟时间后，曲线反映的是本机并行调度下的实际耗时，而不是算法的纯计算复杂度。"
        f"各算法的实际训练设备为 {dev_desc}；不同设备之间的墙钟与吞吐不能直接比较，只有同设备组内可比。"
        "因此“哪个算法更快”必须结合样本效率与设备一起读：在样本昂贵、算力充裕的场景（真实机器人、"
        "需要大量试验成本的工业调参）应选 SAC/TD3；在仿真廉价、需要快速迭代的场景（游戏 AI、仿真预训练）"
        "PPO 的并行采样优势更实用。可直接复算的设备探针与并行调度吞吐见表 5.4。"
    )

    # ---------------- 6.6 ----------------
    rep.h2("6.6  行为与奖励分解")
    rep.figure(ctx.fig("reward_decomp_main"), f"{main} 最终策略的奖励分解（每步平均分量）", 14.5)
    rep.figure(ctx.fig("behavior_montage_main"), f"{main} 训练后策略的行为对比（同一回合的不同时刻）", 13.4)
    rows = []
    for algo in configs.ALGO_ORDER:
        rec = ctx.rec(algo)
        if not rec:
            continue
        rows.append([L[algo], fmt(rec["length"], 0), fmt(rec["vx"], 2), fmt(rec["r_forward"], 2),
                     fmt(rec["r_survive"], 2), fmt(rec["r_ctrl"], 4), fmt(rec["surv"] * 100, 0)])
    rep.table(["算法", "回合长度", "前向速度", "前向奖励/步", "存活奖励/步", "控制代价/步", "存活率(%)"],
              rows, f"{main} 最终策略的行为指标",
              col_widths=[2.2, 2.4, 2.4, 2.7, 2.7, 2.6, 2.4], font_size=8.5)
    cand = [a for a in configs.ALGO_ORDER if ctx.rec(a)]
    fwd_best = max(cand, key=lambda a: ctx.rec(a)["r_forward"])
    fwd_worst = min(cand, key=lambda a: ctx.rec(a)["r_forward"])
    len_best = max(cand, key=lambda a: ctx.rec(a)["length"])
    len_worst = min(cand, key=lambda a: ctx.rec(a)["length"])
    surv_best = max(cand, key=lambda a: ctx.rec(a)["r_survive"])
    rep.p(
        f"奖励分解揭示了回报的来源。前向奖励/步最高的是 {L[fwd_best]}（{fmt(ctx.rec(fwd_best)['r_forward'], 2)}），"
        f"最低的是 {L[fwd_worst]}（{fmt(ctx.rec(fwd_worst)['r_forward'], 2)}）；"
        f"平均回合长度最长的是 {L[len_best]}（{fmt(ctx.rec(len_best)['length'], 0)} 步），"
        f"最短的是 {L[len_worst]}（{fmt(ctx.rec(len_worst)['length'], 0)} 步）；"
        f"存活奖励/步（满额 1.0）最高的是 {L[surv_best]}（{fmt(ctx.rec(surv_best)['r_survive'], 2)}）。"
        "若某算法主要靠存活奖励、而前向奖励接近 0 取得较高回报，则属于“站住不动”的伪高分；"
        "因此只看回报会高估这类策略，必须结合回合长度、前向速度与奖励分解一起评估——"
        "这也是本文把三者一并报告的原因。"
    )

    # ---------------- 6.7 ----------------
    rep.h2("6.7  跨环境对照")
    rep.figure(ctx.fig("curves_gen"), f"{gen} 学习曲线（同一批算法、同一量级预算）", 15.5)
    rep.figure(ctx.fig("final_gen"), f"{gen} 最终性能", 14.0)
    rows = []
    for algo in configs.ALGO_ORDER:
        rec = ctx.rec(algo, gen)
        if not rec:
            continue
        rows.append([L[algo], fmt_pm(rec["final"], rec["final_std"]), fmt(rec["best"]),
                     fmt_pm(rec["auc"], rec["auc_std"]), fmt(rec["fps"])])
    rep.table(["算法", "最终回报", "中期峰值均值（逐种子）", "曲线 AUC", "吞吐(步/秒)"], rows,
              f"{gen} 最终结果（3 个种子）", col_widths=[3.0, 4.4, 3.6, 3.8, 3.2], font_size=9)
    gen_rank = ctx.ranking(gen)
    gen_best = gen_rank[0]
    g_ppo = ctx.rec("ppo", gen)
    g_sac = ctx.rec("sac", gen)
    g_td3 = ctx.rec("td3", gen)
    g_ddpg = ctx.rec("ddpg", gen)
    main_rank = ctx.ranking()
    same_order = gen_rank == main_rank
    if same_order:
        order_note = "排序与主场景一致，说明算法层面的结论具有跨环境一致性，不是某个环境的偶然现象"
    else:
        pos = main_rank.index(gen_best) + 1 if gen_best in main_rank else None
        where = f"在主场景排名第 {pos}" if pos else "在主场景中"
        order_note = (
            f"排序为 {' > '.join(L[a] for a in gen_rank)}，与主场景（{' > '.join(L[a] for a in main_rank)}）并不相同。"
            f"{where} 的 {L[gen_best]} 在这里最强。一个待验证的假设是：它的表现与环境结构相关——"
            "在无终止、每步都有速度奖励的 HalfCheetah 上，失败模式的触发条件与 Walker2d 不同。"
            "但必须说明，TD3 与 DDPG 的学习率并不相同（前者 3e-4、后者 1e-3），且两者都没有配置显式 action_noise（实际为 None）；"
            "因此任何机制解释都只能作为假设，不能当作已验证的结论。"
        )
    higher = [a for a in configs.ALGO_ORDER
              if ctx.rec(a, gen) and ctx.rec(a) and ctx.rec(a, gen)["final"] > ctx.rec(a)["final"]]
    detail = "、".join(
        f"{L[a]} {fmt(ctx.rec(a, gen)['final'])} 对 {fmt(ctx.rec(a)['final'])}"
        for a in configs.ALGO_ORDER if ctx.rec(a, gen) and ctx.rec(a)
    )
    if len(higher) == len([a for a in configs.ALGO_ORDER if ctx.rec(a, gen) and ctx.rec(a)]):
        lead = f"{gen} 上所有算法的绝对回报都高于 {main}（{detail}）"
    else:
        lower = [a for a in configs.ALGO_ORDER if a not in higher and ctx.rec(a, gen) and ctx.rec(a)]
        lead = (
            f"除 {('、'.join(L[a] for a in lower))} 外，各算法在 {gen} 上的绝对回报都远高于 {main}（{detail}）"
        )
    rep.p(f"{lead}。{order_note}")
    def _lead(value, base):
        try:
            v, b = float(value), float(base)
        except (TypeError, ValueError):
            return "—"
        if not (np.isfinite(v) and np.isfinite(b)) or b <= 0:
            return pct(value, base)
        ratio = v / b
        return f"是 PPO 的 {ratio:.1f} 倍" if ratio >= 2 else pct(value, base)

    rep.p(
        f"更有信息量的是相对差距。在 {gen} 上 SAC 的最终回报 {_lead(g_sac.get('final'), g_ppo.get('final'))}，"
        f"而在 {main} 上同一对比为 {_lead(r_sac.get('final'), r_ppo.get('final'))}。"
        "两地的相对差距并不自动给出机制解释：在 n=3、单机单卡且未逐算法调参的条件下，"
        "任务难度对算法排序的影响只能作为描述性观察，不能据此断言因果。"
    )
    gen_worst_algo = gen_rank[-1]
    main_worst_algo = ctx.ranking()[-1]
    rep.table(
        ["指标", main, gen],
        [["回合是否随时终止", "是（摔倒即终止）", "否（固定 1000 步）"],
         ["奖励信号密度", "低（成功信号稀疏）", "高（每步都有速度奖励）"],
         ["最优算法最终回报", fmt(ctx.rec(best)["final"]), fmt(ctx.rec(gen_best, gen)["final"])],
         ["最差算法最终回报", fmt(ctx.rec(main_worst_algo)["final"]), fmt(ctx.rec(gen_worst_algo, gen)["final"])],
         ["最优/最差 比值",
          fmt(ctx.rec(best)["final"] / max(ctx.rec(main_worst_algo)["final"], 1e-9), 2),
          fmt(ctx.rec(gen_best, gen)["final"] / max(ctx.rec(gen_worst_algo, gen)["final"], 1e-9), 2)]],
        "两个环境的难度对照（同预算）",
        col_widths=[4.4, 5.3, 5.3],
    )

    # ---------------- 6.8 ----------------
    rep.h2("6.8  训练过程诊断")
    made = False
    for algo, cap in (
        ("ppo", "PPO 训练诊断：策略熵（负熵损失）、近似 KL 与价值函数解释方差"),
        ("sac", "SAC 训练诊断：自动温度 α 与 critic 损失"),
        ("td3", "TD3 训练诊断：critic 损失"),
    ):
        path = ctx.fig(f"diagnostics_{algo}_{main}")
        if path.exists():
            rep.figure(path, cap, 15.0)
            made = True
    if made:
        rep.p(
            "诊断量能解释曲线背后的机制。PPO 的策略熵随训练下降，说明探索逐渐收敛到较确定的策略；"
            "价值函数的解释方差上升，表明 critic 逐步拟合了回报；近似 KL 始终被裁剪项约束在较小范围，"
            "说明每次更新的策略变化受到限制——这与 PPO 曲线“平滑但爬升慢”的形态一致。"
            "SAC 的 α 在训练早期快速下降：策略一旦找到可复用的奖励来源，就不再需要大的随机性；"
            "critic 损失在早期波动后进入平台期，对应学习曲线的上升段。"
            "这些内部信号可与回报曲线互相印证，实际项目中可用于提前发现无效试验。"
        )


def _sci(value: float) -> str:
    """Format a rate as 3e-4 rather than 0.0003."""
    mant, exp = f"{float(value):.1e}".split("e")
    return f"{mant.rstrip('0').rstrip('.')}e{int(exp)}"


def _sweep_value(label: str) -> float:
    """Numeric part of a sweep label ('1e-3', '512', '3e-4（默认）') — ordering only."""
    try:
        return float(label.split("（")[0])
    except ValueError:
        return float("nan")


def _hp_sweep_section(rep, ctx: Ctx) -> None:
    """7.4: one knob at a time on the best-performing algorithm."""
    sweep = ctx.hp_sweep or {}
    if not sweep:
        return
    sac = configs.ALGO_HPARAMS[configs.HPSWEEP_ALGO]
    rep.p(
        "7.2 与 7.3 说明超参数与预算强耦合，但那两组实验里每个参数只试了一个替代值，"
        "看不出“默认值离最优有多远”。本节对两个环境下都表现最好的 "
        f"{L[configs.HPSWEEP_ALGO]} 做单参数扫描：以消融实验的同预算基线"
        f"（学习率 {_sci(sac['learning_rate'])}、batch_size {sac['batch_size']}）为参照，"
        "学习率与 batch_size 各取三个值，其余超参数与评估协议一律不动"
        f"（{ctx.gen_env}，{configs.HPSWEEP_TIMESTEPS:,} 步，2 个种子）。"
        "参照点没有重训：它与扫描臂同环境、同预算、同种子、同设备，消融实验中已经跑过，"
        "重复训练只会得到同一配置的第二个样本。"
    )
    rows, per_axis = [], []
    for axis, title, default_label in configs.HPSWEEP_AXES:
        items = sorted(
            [(val, rec) for (ax, val), rec in sweep.items() if ax == axis],
            key=lambda item: _sweep_value(item[0]),
        )
        if not items:
            continue
        per_axis.append((axis, title, default_label, items))
        for val, rec in items:
            vals = [v for v in (rec.get("vals") or []) if _finite(v)]
            spread = max(vals) - min(vals) if len(vals) > 1 else 0.0
            rows.append([title, val, fmt_pm(rec["mean"], rec["std"]), fmt(spread), str(rec["n"])])
    if rows:
        rep.table(["参数", "取值", "最终回报", "种子极差", "种子数"], rows,
                  f"SAC 单参数扫描的最终回报（{ctx.gen_env}，{configs.HPSWEEP_TIMESTEPS//1000}k 步）",
                  col_widths=[3.6, 4.4, 4.8, 2.6, 2.0], font_size=9)
    rep.figure(ctx.fig("hp_sweep"),
               "SAC 的学习率与 batch_size 扫描曲线（实线为默认值，虚线为扫描值，点线为各随机种子）", 16.0)

    notes = []
    for axis, title, default_label, items in per_axis:
        base = sweep.get((axis, default_label))
        if not base or not _finite(base["mean"]):
            continue
        others = [(val, rec) for val, rec in items if val != default_label and _finite(rec["mean"])]
        if not others:
            continue
        best_val, best_rec = max(others, key=lambda item: item[1]["mean"])
        if base["mean"] > best_rec["mean"]:
            best_val, best_rec = default_label.split("（")[0], base
        parts = "、".join(
            f"{val} 为 {fmt(rec['mean'])}（{pct(rec['mean'], base['mean'])}）" for val, rec in others
        )
        notes.append(
            f"{title}：默认值 {default_label.split('（')[0]} 的最终回报为 {fmt(base['mean'])}，{parts}；"
            f"该轴的最高回报出现在{best_val}（{fmt(best_rec['mean'])}），"
            f"相对默认值 {pct(best_rec['mean'], base['mean'])}。"
        )
    if notes:
        rep.bullets(notes, size=11.5)

    gaps, spans = [], []
    for axis, title, default_label, items in per_axis:
        base = sweep.get((axis, default_label))
        if not base or not _finite(base["mean"]):
            continue
        means = [rec["mean"] for _val, rec in items if _finite(rec["mean"])]
        if len(means) > 1:
            spans.append((max(means) - min(means), title))
        for val, rec in items:
            if val == default_label or not _finite(rec["mean"]):
                continue
            noise = 2 * max(rec["std"], base["std"])
            gaps.append((abs(rec["mean"] - base["mean"]), noise, title, val, rec, base))
    if gaps:
        diff, noise, title, val, rec, base = max(gaps, key=lambda row: row[0])
        text = (
            f"把六个扫描值与默认值放在一起看，偏离最大的是{title}={val}："
            f"{fmt(rec['mean'])} 对 {fmt(base['mean'])}（{pct(rec['mean'], base['mean'])}），"
            f"绝对差 {fmt(diff)}"
        )
        if diff > noise:
            text += (f"，大于两个配置各自 2 倍种子标准差中的较大者（{fmt(noise)}）；"
                     "也就是说，这一改动带来的差异已经超出 2 个种子能解释的波动范围")
        else:
            text += (f"，未超过两个配置各自 2 倍种子标准差中的较大者（{fmt(noise)}）；"
                     "在只有 2 个种子的前提下只能记为“方向性提示”，不能断言该取值更好")
        rep.p(text + "。")
    if len(spans) >= 2:
        spans.sort(reverse=True)
        (big, big_title), (small, small_title) = spans[0], spans[1]
        if big > small * 1.15:
            which = f"{big_title}对结果的影响明显更大，调参预算应优先投在这条轴上"
        else:
            which = "两条轴的跨度接近，说明这一对参数在本任务上的敏感度相当"
        rep.p(
            f"两条轴的取值跨度带来的回报差并不相同：{big_title}为 {fmt(big)}，"
            f"{small_title}为 {fmt(small)}；{which}。"
            "这就是“超参数敏感性”的可测形式——同样的调参预算，投在敏感的那条轴上收益高得多；"
            "而调参本身必须带着种子方差一起看，否则很容易把噪声当成调优结果。"
        )

    # Repeated run check: the sweep's lr=1e-3 arm is the same configuration as the
    # ablation's lr1e-3 arm, so a bit-identical result is a free reproducibility test.
    abl_lr = {
        int(run["seed"]): float(run["final_eval_mean"]) for run in ctx.summary["runs"]
        if configs.is_ablation_run(run) and run["algo"] == configs.HPSWEEP_ALGO
        and (run.get("suffix") or "") == "lr1e-3"
    }
    sweep_lr = {
        int(run["seed"]): float(run["final_eval_mean"]) for run in ctx.summary["runs"]
        if configs.is_hp_sweep_run(run) and (run.get("suffix") or "") == "lr1e-3"
    }
    shared = sorted(set(abl_lr) & set(sweep_lr))
    same = [abl_lr[s] for s in shared if abs(abl_lr[s] - sweep_lr[s]) < 1e-6]
    if len(shared) >= 2 and len(same) == len(shared):
        rep.p(
            f"顺带得到一个可复现性证据：扫描中学习率 1e-3 这一臂与消融实验的同名臂配置完全相同，"
            f"两次独立训练在{'、'.join(f'种子 {s}' for s in shared)}上给出的终评值逐一相同"
            f"（{'、'.join(fmt(v) for v in same)}）。固定种子下整条流水线（环境、数据顺序、优化器）"
            "是逐位可复现的，这也说明本文的曲线差异来自配置而非运行噪声。"
        )


def _sweep_conclusion(ctx: Ctx) -> str:
    """Conclusion item (4): how much a knob moves the result, versus switching algorithm."""
    sweep = ctx.hp_sweep or {}
    axis, _title, default_label = configs.HPSWEEP_AXES[0]
    base = sweep.get((axis, default_label))
    values = [(val, rec) for (ax, val), rec in sweep.items() if ax == axis and _finite(rec["mean"])]
    if not base or not _finite(base["mean"]) or not values:
        return "工程细节（归一化、并行采样、学习率）能改变同一算法的结果量级。"
    best_val, best = max(values, key=lambda item: item[1]["mean"])
    sac, ppo = ctx.rec("sac", ctx.gen_env), ctx.rec("ppo", ctx.gen_env)
    text = (
        f"超参数能改变同一算法的结果量级：{L[configs.HPSWEEP_ALGO]} 的学习率由 "
        f"{default_label.split('（')[0]} 改为 {best_val} 后，{ctx.gen_env} 上的终评由 "
        f"{fmt(base['mean'])} 变为 {fmt(best['mean'])}（{pct(best['mean'], base['mean'])}）"
    )
    if _finite(sac.get("final")) and _finite(ppo.get("final")) and ppo["final"]:
        text += (
            f"；但这一幅度仍小于换算法——同环境上 SAC 的终评是 PPO 的 "
            f"{sac['final'] / ppo['final']:.1f} 倍。调参首先要用于排除“配置性低估”，"
            "而不是用来改写算法排序。"
        )
    else:
        text += "。调参首先要用于排除“配置性低估”，而不是用来改写算法排序。"
    return text


def chapter7(rep, ctx: Ctx) -> None:
    reps = ctx.ablation
    rep.new_chapter("消融实验")
    rep.h2("7.1  实验设置")
    rep.p(
        f"消融在 {ctx.gen_env} 上进行，每个配置 2 个种子、{configs.ABLATION_TIMESTEPS:,} 步预算，"
        "并且每一组都包含一个同等预算的基线臂——不能拿消融臂去和不同预算的主实验比较，否则结论无效。"
        "被移除或被放大的都是该算法的关键机制或工程实践。"
    )
    rep.p(
        f"本章共三组实验：消融臂 {len(build_jobs('ablation'))} 次训练、"
        f"PPO 的 rollout 长度扫描 {len(build_jobs('ppo_rollout'))} 次、"
        f"SAC 的单参数扫描 {len(build_jobs('hp_sweep'))} 次，"
        "全部共用同一评估协议与同一套评估种子。"
    )
    rows = []
    desc = {
        "baseline": "同预算基线", "nenv1": "n_envs 由 8 降为 1", "vecnorm": "观测/奖励归一化",
        "lr1e-3": f"学习率 ×{ablation_lr_factor():.2f}（1e-3）", "noent": "关闭自动熵温度",
        "delay1": "去掉延迟更新（delay=1）", "nosmooth": "去掉目标策略平滑",
    }
    for (algo, arm), rec in sorted(reps.items()):
        rows.append([L.get(algo, algo), desc.get(arm, arm), fmt_pm(rec["mean"], rec["std"]), str(rec["n"])])
    if rows:
        rep.table(["算法", "配置", "最终回报", "种子数"], rows, "消融实验的最终回报",
                  col_widths=[2.8, 6.2, 4.4, 2.4], font_size=9)

    rep.h2("7.2  结果与分析")
    rep.figure(ctx.fig("ablation"), "消融实验学习曲线（实线为同预算基线，虚线为改动后的配置）", 16.0)
    notes = []

    def _note(algo: str, arm: str, label: str, if_up: str, if_down: str) -> str | None:
        base, var = reps.get((algo, "baseline")), reps.get((algo, arm))
        if not (base and var) or not _finite(base["mean"]):
            return None
        up = var["mean"] > base["mean"]
        return (f"{label}：最终回报由同预算基线的 {fmt(base['mean'])} 变为 {fmt(var['mean'])}"
                f"（{pct(var['mean'], base['mean'])}）。{if_up if up else if_down}")

    for text in (
        _note("ppo", "nenv1", "并行采样环境数（8 → 1）",
              "在固定预算下，单环境采样意味着每次策略更新吃到的数据更少、单位预算内的更新次数更多，"
              "这对 on-policy 算法反而有利——与 7.3 节的“更新次数”解释一致",
              "单环境采样使连续步之间高度相关，优势估计方差变大、探索多样性下降，是 PPO 训练中容易被忽视的细节"),
        _note("ppo", "vecnorm", "观测/奖励归一化",
              "归一化改善了价值函数的拟合条件，在该配置下带来正收益",
              "奖励归一化改变了价值函数的目标尺度，与 PPO 的 vf_coef 与裁剪范围不再匹配，"
              "归一化观测带来的收益不足以抵消这一副作用——这说明“加归一化”并非无条件正确的经验法则"),
        _note("sac", "lr1e-3", "SAC 学习率（3e-4 → 1e-3）",
              "该任务奖励密集、梯度稳定，可以承受更激进的学习率，收敛明显更快",
              "off-policy 算法每步都更新、actor 与目标网络互相耦合，对学习率远比 PPO 敏感，"
              "过大的步长会把 Q 估计推向发散"),
        _note("sac", "noent", "关闭 SAC 的自动熵温度",
              "该配置下观察到的差异落在 2 个种子的波动范围内，不能据此断言熵项无效",
              "关闭熵项（ent_coef=0.0）会移除熵驱动的探索奖励，而不是造成“随机性过大”；"
              "观察到的下降可能来自探索不足，也可能只是 2 个种子的噪声，机制解释只能作为假设"),
        _note("td3", "delay1", "TD3 延迟更新（delay 2 → 1）",
              "在 2 个种子下只能描述差异，不能据此否定延迟更新的作用",
              "在 2 个种子下只能描述差异；一个待验证的假设是 actor 更新过快会追逐尚未收敛的 critic"),
        _note("td3", "nosmooth", "TD3 目标策略平滑（去除）",
              "在 2 个种子下只能描述差异，平滑项的作用需要更多种子才能判定",
              "在 2 个种子下只能描述差异；机制上平滑项抑制 Q 函数在动作维度的尖峰，但这需要更多种子验证"),
    ):
        if text:
            notes.append(text)
    if notes:
        rep.bullets(notes, size=11.5)
    widest = ctx.max_spread()
    abl_range = ablation_seed_range(ctx.summary)
    if widest:
        env, algo, spread, lo, hi, _ = widest
        range_text = (
            f"本课题主/对照实验中同一配置不同种子的最终回报极差最大为 {fmt(spread)}"
            f"（{env} 上的 {L[algo]}，{fmt(lo)} 对 {fmt(hi)}）"
        )
    else:
        range_text = "本课题主/对照实验中同一配置不同种子的最终回报极差见附录 C"
    if abl_range:
        aspread, key, alo, ahi = abl_range
        range_text += f"，消融臂的种子极差最大为 {fmt(aspread)}（{L[key[0]]}/{key[1]}，{fmt(alo)} 对 {fmt(ahi)}）"
    rep.p(
        "需要强调统计功效：上表每组只有 2 个种子，而" + range_text + "。"
        "因此当“组间差异”小于“种子间标准差”时，正确结论是“无法判定”，而不是“有提升”。"
        "TD3 的两次消融、以及 PPO 归一化臂之外的若干差异都属于这种情况。"
        "这也是本文把主实验的种子数设为 3、并坚持同时报告均值与标准差的原因。"
    )

    rollout_gain = None
    rep.h2("7.3  PPO 的 rollout 长度与预算匹配")
    rep.figure(ctx.fig("ppo_rollout"), "PPO 在不同 rollout 长度下的学习曲线（Walker2d-v5，同等 150k 预算）", 14.5)
    sweep: dict[str, list[float]] = {}
    for run in ctx.summary["runs"]:
        if run.get("exp") != "ppo_rollout" or run["env_id"] != ctx.main_env:
            continue
        sweep.setdefault(run.get("suffix") or "nsteps2048", []).append(run["final_eval_mean"])
    if sweep:
        rows = []
        labels = {"nsteps2048": "n_steps=2048（默认）", "nsteps1024": "n_steps=1024", "nsteps512": "n_steps=512"}
        n_env = configs.ALGO_HPARAMS["ppo"]["n_envs"]
        updates = {
            key: f"≈{ctx.budget_main // (int(key.replace('nsteps', '')) * n_env)}"
            for key in labels
        }
        for key in ("nsteps2048", "nsteps1024", "nsteps512"):
            if key not in sweep:
                continue
            vals = np.array([v for v in sweep[key] if _finite(v)], dtype=float)
            rows.append([labels[key], updates[key],
                         fmt_pm(vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0)])
        rep.table(["配置", "预算内策略更新次数", "最终回报"], rows,
                  f"PPO 的更新次数与最终性能（Walker2d-v5，{ctx.budget_main//1000}k 步）",
                  col_widths=[5.4, 4.6, 5.0], font_size=9)
        base = sweep.get("nsteps2048", [np.nan])
        short = sweep.get("nsteps512", [np.nan])
        rollout_gain = pct(np.nanmean(short), np.nanmean(base))
        upd_2048 = ctx.budget_main // (2048 * n_env)
        upd_512 = ctx.budget_main // (configs.ALGO_HPARAMS["ppo"]["n_steps"] * n_env)
        rep.p(
            "这一组实验回答了一个方法论问题：同一个算法在同一预算下，性能可以相差数倍，"
            "差别只来自“一次策略更新用多少数据”。PPO 的默认 n_steps=2048 配合 "
            f"{n_env} 个并行环境，意味着每 {2048*n_env:,} 步才更新一次策略；"
            f"在 {ctx.budget_main:,} 步的预算里只有约 {upd_2048} 次更新，策略几乎没有机会调整。"
            f"把 n_steps 降到 {configs.ALGO_HPARAMS['ppo']['n_steps']} 后更新次数提升到约 {upd_512} 次，"
            f"最终回报由 {fmt(np.nanmean(base))} 变为 {fmt(np.nanmean(short))}"
            f"（{pct(np.nanmean(short), np.nanmean(base))}）。"
            "这说明“超参数”不是全局常量，而是与预算强耦合：预算越短，越需要更频繁的策略更新。"
            f"基于这一证据，本文主实验中的 PPO 最终采用 n_steps={configs.ALGO_HPARAMS['ppo']['n_steps']}（见 5.2 节），"
            "而不是照搬为百万步预算设计的默认值 2048——否则 on-policy 算法会被预算本身系统性低估。"
        )

    rep.h2("7.4  SAC 的单参数扫描")
    _hp_sweep_section(rep, ctx)

    rep.h2("7.5  小结")
    rep.p(
        "消融实验与主实验互为补充：算法层面的差异（on/off-policy、是否单 Q、是否延迟更新）决定性能量级，"
        "而工程层面的细节（并行采样、归一化、学习率）决定能否把算法潜力发挥出来。"
        "7.3 与 7.4 让这两种贡献有了可比的量级：同一算法内调参可以把终评提高数十个百分点到接近 2 倍，"
        "但仍明显小于换算法的差距。因此这些细节的价值在于“不让算法被配置系统性拖累”，"
        "而不是用来替代算法选择——PPO 的 rollout 长度就是最典型的一例：同一个算法、同一预算，"
        + (f"只改一个数值，终评就提高 {rollout_gain.lstrip('+')}。" if rollout_gain else "")
        + "对课程设计与实际项目而言，这是最经济的一类优化。"
    )


def chapter8(rep, ctx: Ctx) -> None:
    r_ppo, r_sac = ctx.rec("ppo"), ctx.rec("sac")
    ppo_peers = ctx.same_device_groups().get(ctx.device("ppo"), [])
    if "sac" in ppo_peers:
        ppo_reason = (
            f"同设备吞吐约为 SAC 的 {fmt(r_ppo['fps'] / max(r_sac['fps'], 1e-9), 1)} 倍；"
            "超参不敏感、多环境并行天然契合"
        )
    else:
        ppo_reason = (
            f"与 SAC 不同设备（PPO={ctx.device('ppo')}、SAC={ctx.device('sac')}），"
            "吞吐不直接比较；超参不敏感、多环境并行天然契合"
        )
    rep.new_chapter("讨论")
    rep.h2("8.1  工程选型建议")
    rep.table(
        ["场景特征", "推荐算法", "理由"],
        [["仿真廉价、需要快速迭代（游戏 AI、课程实验）", "PPO", ppo_reason],
         ["样本昂贵（真实机器人、工业试验）", "SAC", "off-policy 数据复用；最大熵带来更鲁棒的探索"],
         ["确定性控制、追求收敛速度", "TD3", "双 Q + 延迟更新 + 目标平滑；方差通常低于单 Q 的 DDPG"],
         ["需要基线对照或历史复现", "DDPG", "作为“未加改进”的确定性基线，用于说明改进项的价值"]],
        "按场景特征选择算法",
        col_widths=[7.0, 2.4, 6.6], font_size=9,
    )
    rep.h2("8.2  失败模式")
    rep.bullets([
        "DDPG 的 Q 值高估崩溃：单 Q 网络 + 每步更新 actor，使策略倾向选择被高估的动作，"
        "错误通过自举不断放大，可能表现为回报突然下挫；",
        "PPO 的保守停滞：裁剪范围限制了单次策略变化，若探索不足，策略会稳定停在“站住不动”的局部最优，"
        "表现为曲线平滑但长期不涨；",
        "TD3 的种子敏感性：本实验没有配置显式 action_noise（实际为 None），因此不能把差异归因于"
        "“目标平滑噪声与探索噪声耦合”；观察到的种子差异只是一个待验证假设，可能来自初始化、目标平滑设定"
        "或离策略数据的偶然性；",
        "SAC 的温度失衡：α 若在训练早期下降过快，后期探索不足；本课题的诊断曲线中 α 在早期快速下降，"
        "这既带来了稳定性，也可能限制后期探索能力。",
    ])
    rep.h2("8.3  实验局限")
    groups = ctx.same_device_groups()
    device_note = (
        "GPU 与 CPU 混合调度使不同算法的墙钟时间不可直接比较"
        if len(groups) > 1 else
        "所有算法在同一设备上运行，墙钟可横向比较，但仍受并行调度与进程争用影响"
    )
    rep.bullets([
        f"预算限制：主场景 {ctx.budget_main//1000}k 步不足以让 Walker2d 学出稳定步态，"
        "因此本文结论主要体现在“同等预算下的相对排序”与“样本效率”上，而不是“最终最优性能”；",
        "种子数量：每个配置 3 个种子，95% t 区间较宽，均值差异在 10% 以内时应视为不可区分；",
        "超参数：为保证公平，采用文献标准配置而非逐算法调优，调优后的绝对数值会更高，但相对排序通常不变；"
        "7.4 节只对 SAC 的学习率与 batch_size 各扫了三个值、每条轴 2 个种子，"
        "其余算法与其余参数的敏感性尚未测量；",
        f"设备与并行调度：{device_note}；本文在 5.4 与 6.5 节明确标注设备，并只做同设备比较；",
        "单机单卡：未探索分布式训练，也未测试更大网络带来的收益变化。",
    ])


def chapter9(rep, ctx: Ctx, meta: dict) -> None:
    r_ppo, r_sac, r_td3, r_ddpg = (ctx.rec(a) for a in ("ppo", "sac", "td3", "ddpg"))
    rep.new_chapter("结论与展望")
    rep.p(
        "本文完成了从环境配置到算法对比的完整闭环：搭建了 Gymnasium + MuJoCo + Stable-Baselines3 的连续控制"
        f"实验平台，以 {ctx.main_env} 为挑战性主场景、{ctx.gen_env} 为难度对照，系统训练并比较了 PPO、SAC、TD3 "
        f"与 DDPG 四种算法，共完成 {meta['n_runs']} 次独立训练、{meta['n_steps']:,} 步环境交互，"
        "并从样本效率、稳定性、计算成本、行为合理性四个维度给出定量结论与工程建议。"
    )
    p_sac = ctx.paired("sac", "ppo")
    p_td3 = ctx.paired("td3", "ppo")
    main_rank = ctx.ranking()
    rep.p(
        f"主要结论：（1）在 {ctx.main_env} 上，按最终回报的排序为 "
        f"{' > '.join(L[a] for a in main_rank)}；"
        f"终评均值 SAC {fmt(r_sac['final'])}、TD3 {fmt(r_td3['final'])}、"
        f"PPO {fmt(r_ppo['final'])}、DDPG {fmt(r_ddpg['final'])}；"
        f"n={len(p_sac['seeds'])} 的配对检验 p={p_sac['p']:.3f}（SAC vs PPO）与 "
        f"p={p_td3['p']:.3f}（TD3 vs PPO），样本量不足以宣称统计显著，只能作为描述性差异报告；"
        f"（2）{ctx.throughput_note()}，样本成本与算力成本的权衡应作为选型第一原则；"
        "（3）连续控制中最需要报告的是跨种子方差与行为合理性，而不是单次最高回报；"
        f"（4）{_sweep_conclusion(ctx)}"
    )
    rep.p(
        "后续工作可以从三个方向展开：一是把预算提升到 1M 步以上，考察各算法收敛后的性能上限；"
        "二是引入 HER、奖励塑形、课程学习等改进，针对 Walker2d 的稀疏成功信号做专门优化；"
        "三是把框架扩展到真实机器人或更高维的人形机器人（Humanoid-v5），检验结论的可迁移性。"
    )


def references(rep) -> None:
    rep.new_chapter("参考文献")
    refs = [
        "[1] Mnih V, Kavukcuoglu K, Silver D, et al. Human-level control through deep reinforcement learning[J]. Nature, 2015, 518(7540): 529-533.",
        "[2] Lillicrap T P, Hunt J J, Pritzel A, et al. Continuous control with deep reinforcement learning[C]// ICLR, 2016.",
        "[3] Todorov E, Erez T, Tassa Y. MuJoCo: A physics engine for model-based control[C]// IEEE/RSJ IROS, 2012: 5026-5033.",
        "[4] Towers M, Kwiatkowski A, Terry J, et al. Gymnasium: A standard interface for reinforcement learning environments[J]. arXiv:2407.17032, 2024.",
        "[5] Schulman J, Wolski F, Dhariwal P, et al. Proximal policy optimization algorithms[J]. arXiv:1707.06347, 2017.",
        "[6] Haarnoja T, Zhou A, Abbeel P, Levine S. Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor[C]// ICML, 2018: 1861-1870.",
        "[7] Fujimoto S, van Hoof H, Meger D. Addressing function approximation error in actor-critic methods[C]// ICML, 2018: 1587-1596.",
        "[8] Raffin A, Hill A, Gleave A, et al. Stable-Baselines3: Reliable reinforcement learning implementations[J]. JMLR, 2021, 22(268): 1-8.",
        "[9] Schulman J, Moritz P, Levine S, et al. High-dimensional continuous control using generalized advantage estimation[C]// ICLR, 2016.",
        "[10] Henderson P, Islam R, Bachman P, et al. Deep reinforcement learning that matters[C]// AAAI, 2018: 3207-3214.",
    ]
    from docx.shared import Cm, Pt

    for ref in refs:
        para = rep.doc.add_paragraph()
        para.paragraph_format.line_spacing = 1.35
        para.paragraph_format.space_after = Pt(4)
        para.paragraph_format.left_indent = Cm(0.8)
        para.paragraph_format.first_line_indent = Cm(-0.8)
        from rl_class.report_style import SONG, set_run_font

        set_run_font(para.add_run(ref), SONG, 10.5)


def appendices(rep, ctx: Ctx) -> None:
    rep.new_appendix("A", "项目结构与交付物")
    rep.p("项目采用 src-layout，代码与产物严格分离，任何一次实验都可以从命令行复现：")
    rep.code("""
rl-class/
├── src/rl_class/
│   ├── configs.py           # 环境/算法/超参数/预算的唯一事实来源
│   ├── common.py            # 环境构造、向量化、模型构建、评估回调
│   ├── train.py             # 单次训练入口（含 20 回合最终评估）
│   ├── run_experiments.py   # 实验矩阵 + 并行调度 + 断点续跑
│   ├── analyze.py           # 日志汇总、指标计算、全部图表
│   ├── record_video.py      # 策略渲染为 mp4 与帧拼图
│   ├── report_style.py      # docx 排版工具
│   ├── report_data.py       # 报告数据准备
│   ├── report_body_a.py     # 报告正文（封面/摘要/1-5 章）
│   ├── report_body_b.py     # 报告正文（6-9 章/参考文献/附录）
│   └── make_report.py       # 生成 docx 并转 PDF
├── results/
│   ├── runs/<实验>/<算法>/<环境>/<种子>/   # 模型、eval.csv、progress.csv、run_meta.json
│   ├── figures/            # 报告用图
│   ├── tables/             # 指标汇总 CSV
│   └── videos/             # 策略演示视频
├── docs/report.docx, docs/report.pdf
├── requirements.txt
└── README.md
""")
    rep.p("results/tables 下的 CSV 是报告全部数字的来源，可直接用 pandas 复核；results/runs 下每个目录都保存了"
          "完整日志、最终模型与最佳模型，可独立重新评估。")

    rep.new_appendix("B", "复现命令")
    lines = [
        "# 1) 环境",
        "conda create -n rl_gym python=3.10 -y",
        "conda activate rl_gym",
        "pip install -r requirements.txt",
        "",
        "# 2) 训练：命令与实验结果矩阵同源（build_matrix），每条都可中断后续跑",
    ]
    for exp in configs.ALL_EXPERIMENTS:
        jobs = build_jobs(exp)
        lines.append(f"python -m rl_class.run_experiments --exp {exp} --workers 6")
        lines.append(f"#   {len(jobs)} jobs, {sum(j.timesteps for j in jobs):,} env steps")
    lines += [
        "",
        "#   注意：不要显式传 --device，它会被写进 hparams.device 使已有存档重跑；",
        "#   设备分配由 configs.ALGO_DEVICE 决定（PPO→CPU，SAC/TD3/DDPG→GPU）",
        "",
        "# 3) 先渲染视频/拼图，再汇总（拼图会被登记进 summary.json）",
        "python -m rl_class.record_video --exp main",
        "python -m rl_class.record_video --exp halfcheetah",
        "",
        "# 4) 汇总指标与出图",
        "python -m rl_class.analyze --exps " + " ".join(configs.ALL_EXPERIMENTS),
        "",
        "# 5) 生成报告（docx + pdf）",
        "python -m rl_class.make_report",
    ]
    rep.code("\n".join(lines))
    rep.p("调度器以 DONE 标记文件判断某次训练是否完成，但 DONE 只是必要条件：还会校验 run_meta.json 的"
          "timesteps/hparams/suffix、eval.csv 至少有一行评估、final_model.zip 是否存在。"
          "中断后重新执行同一条命令即可续跑，不会重复训练。")

    rep.new_appendix("C", "完整实验明细")
    rep.p("下表列出全部主实验与对照实验训练明细，用于核对正文中的统计量。")
    rows = []
    for run in ctx.summary["runs"]:
        if not configs.is_main_run(run):
            continue
        rows.append([run["env_id"].replace("-v5", ""), L.get(run["algo"], run["algo"]), str(run["seed"]),
                     fmt(run["final_eval_mean"]), fmt(run["best_eval_reward"]),
                     fmt(run["mean_episode_length"], 0), fmt(run["train_seconds"] / 60)])
    rep.table(["环境", "算法", "种子", "最终回报", "中期峰值", "回合长度", "时长(分)"], rows,
              "全部主实验与对照实验明细",
              col_widths=[3.0, 2.0, 1.5, 2.5, 2.5, 2.3, 2.1], font_size=8)

    abl_rows = [r for r in ctx.summary["runs"] if r.get("exp") == "ablation"]
    if abl_rows:
        rows = [[L.get(r["algo"], r["algo"]), r.get("suffix") or "baseline", str(r["seed"]),
                 fmt(r["final_eval_mean"]), fmt(r["best_eval_reward"])] for r in abl_rows]
        rep.table(["算法", "配置", "种子", "最终回报", "中期峰值"], rows, "消融实验明细",
                  col_widths=[2.6, 4.2, 1.8, 3.2, 3.2], font_size=8)
