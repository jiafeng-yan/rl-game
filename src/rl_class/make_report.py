"""Assemble the report: docx via python-docx, then PDF via LibreOffice.

    python -m rl_class.make_report            # docx + pdf
    python -m rl_class.make_report --no-pdf
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from rl_class import configs, report_body_a as A, report_body_b as B
from rl_class.report_data import Ctx, build_ablation, build_hp_sweep, build_stats, load_summary
from rl_class.report_style import SONG, TIMES, Report, add_field
from rl_class.run_experiments import expected_run_keys, run_key
from docx.enum.text import WD_ALIGN_PARAGRAPH


def build_meta(summary: dict) -> dict:
    runs = summary["runs"]
    total_seconds = float(np.nansum([float(r.get("train_seconds", np.nan)) for r in runs]))
    total_steps = int(sum(float(r.get("timesteps", 0) or 0) for r in runs))
    main_runs = [r for r in runs if configs.is_main_run(r)]
    sweep_runs = [r for r in runs if configs.is_hp_sweep_run(r)]
    abl_runs = [r for r in runs if configs.is_ablation_run(r)]
    abl_arms = len({(r["algo"], r.get("suffix") or "baseline") for r in abl_runs})
    return {
        "n_runs": len(runs),
        "n_main_runs": len(main_runs),
        "n_ablation_runs": len(abl_runs),
        "n_sweep_runs": len(sweep_runs),
        "n_extra_runs": len(runs) - len(main_runs),
        "n_ablation_arms": abl_arms,
        "n_steps": total_steps,
        "wall_time": f"{total_seconds / 3600:.1f} 小时",
        "cpu_minutes": f"{total_seconds / 60:.0f} 核·分钟",
        "hardware": "AMD Ryzen 7 5800H (8C/16T) · 16 GB RAM · NVIDIA RTX 3070 Laptop 8 GB · Windows 11",
    }


def make_document(summary: dict, ctx: Ctx, meta: dict) -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.4)
    section.left_margin = Cm(2.6)
    section.right_margin = Cm(2.4)

    style = doc.styles["Normal"]
    style.font.name = TIMES
    style.font.size = Pt(12)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), SONG)

    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(footer_p, "PAGE")

    rep = Report(doc, configs.FIGURES_DIR / "eq")
    rep.ctx = ctx
    ctx.meta = meta

    A.cover(rep)
    A.abstract(rep, ctx, meta)
    A.toc(rep)
    A.chapter1(rep, ctx)
    A.chapter2(rep, ctx, meta)
    A.chapter3(rep, ctx)
    A.chapter4(rep, ctx)
    A.chapter5(rep, ctx, meta)
    B.chapter6(rep, ctx)
    B.chapter7(rep, ctx)
    B.chapter8(rep, ctx)
    B.chapter9(rep, ctx, meta)
    B.references(rep)
    B.appendices(rep, ctx)
    return doc


REQUIRED_SUMMARY_KEYS = ("runs", "figures", "aggregate", "config", "matrix")
REQUIRED_RUN_FIELDS = (
    "exp", "algo", "env_id", "seed", "suffix", "timesteps", "hparams",
    "final_eval_mean", "final_eval_timestep", "curve_end_timestep", "auc",
)
REQUIRED_FIGURES = (
    "curves_main", "final_main", "sample_eff_main", "time_main", "per_seed_main",
    "reward_decomp_main", "curves_gen", "final_gen", "sample_eff_gen", "time_gen",
    "per_seed_gen", "reward_decomp_gen", "ppo_rollout", "ablation", "hp_sweep", "compute",
    "behavior_montage_main", "algo_diagram", "env_frames",
)


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else configs.PROJECT_ROOT / path


def validate_summary(summary: dict) -> list[str]:
    problems: list[str] = []
    for key in REQUIRED_SUMMARY_KEYS:
        if key not in summary:
            problems.append(f"summary.json 缺少字段: {key}")
    runs = summary.get("runs") or []
    if not runs:
        problems.append("summary.json 的 runs 为空")
    for run in runs:
        for field in REQUIRED_RUN_FIELDS:
            if field not in run:
                problems.append(
                    f"run {run.get('exp')}/{run.get('algo')}/seed{run.get('seed')}"
                    f"{run.get('suffix') or ''} 缺少字段: {field}"
                )
    found = {run_key(run) for run in runs}
    missing = expected_run_keys() - found
    for key in sorted(missing):
        exp, algo, env_id, seed, suffix = key
        tag = f"_{suffix}" if suffix else ""
        problems.append(f"缺少实验: {exp}/{algo}/{env_id}/seed{seed}{tag}")
    return problems


def validate_figures(summary: dict) -> list[str]:
    problems: list[str] = []
    figures = summary.get("figures") or {}
    for name in REQUIRED_FIGURES:
        value = figures.get(name)
        if not value:
            problems.append(f"summary.json 未登记图: {name}")
        elif not _resolve(value).exists():
            problems.append(f"图文件不存在: {name} -> {value}")
    return problems


def to_pdf(docx_path: Path) -> Path | None:
    # No machine-specific absolute install paths: rely on PATH or SOFFICE_BIN.
    soffice = os.environ.get("SOFFICE_BIN") or shutil.which("soffice") or shutil.which("soffice.exe")
    if not soffice:
        print("!! 未找到 LibreOffice（请加入 PATH 或设置 SOFFICE_BIN）")
        return None
    cmd = [soffice, "--headless", "--norestore", "--convert-to", "pdf",
           "--outdir", str(docx_path.parent), str(docx_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    pdf = docx_path.with_suffix(".pdf")
    if proc.returncode != 0 or not pdf.exists():
        print("PDF 转换失败:", (proc.stdout or "")[-400:], (proc.stderr or "")[-400:])
        return None

    # A zero-byte or truncated PDF must not be reported as a successful build.
    try:
        import pymupdf

        with pymupdf.open(pdf) as doc:
            pages = doc.page_count
    except Exception as exc:  # noqa: BLE001 - any parser failure means a bad PDF
        print(f"PDF 无法解析: {exc}")
        return None
    size = pdf.stat().st_size
    if pages < 10 or size < 50_000:
        print(f"PDF 校验失败: pages={pages}, size={size} bytes")
        return None
    print(f"PDF 校验通过: pages={pages}, size={size/1024:.0f} KB")
    return pdf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    summary = load_summary()
    problems = validate_summary(summary) + validate_figures(summary)
    if problems:
        print(f"!! 报告构建中止：发现 {len(problems)} 个问题", file=sys.stderr)
        for problem in problems:
            print("  -", problem, file=sys.stderr)
        sys.exit(1)
    stats = build_stats(summary)
    ablation = build_ablation(summary)
    ctx = Ctx(summary=summary, stats=stats, ablation=ablation, hp_sweep=build_hp_sweep(summary))
    meta = build_meta(summary)

    print(f"runs={meta['n_runs']} steps={meta['n_steps']:,} wall={meta['wall_time']}")
    for (env, algo), rec in sorted(stats.items()):
        print(f"  {env:<15} {algo:<5} final={rec['final']:>8.1f} ± {rec['final_std']:>6.1f}  fps={rec['fps']:>6.1f}")

    doc = make_document(summary, ctx, meta)
    out = Path(args.out) if args.out else configs.DOCS_DIR / "report.docx"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    print("docx:", out, f"({out.stat().st_size/1024:.0f} KB)")

    if not args.no_pdf:
        pdf = to_pdf(out)
        if not pdf:
            sys.exit(1)
        print("pdf :", pdf, f"({pdf.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
