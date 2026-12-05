"""Export clean 20-case MNIST + CIFAR-10 summary table to Excel (.xlsx) with MAS_Result (SUCCESS/FAILED)."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def _safe_float(v):
    return float(v) if isinstance(v, (int, float)) else None


def _count_promotions(events_path: Path) -> int:
    if not events_path.exists():
        return 0
    n = 0
    for line in events_path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("kind") == "evaluation" and (r.get("verdict") or {}).get("decision") == "PROMOTE":
            n += 1
    return n


def _at_unsolved(raw_dir: Path) -> bool:
    pkl = raw_dir / "result" / "autotrainer_result.pkl"
    if not pkl.exists():
        return False
    try:
        mp = str(pickle.load(pkl.open("rb")).get("model_path", ""))
        return "unsolved" in mp.lower()
    except Exception:
        return False


def _mas_result_label(issue: str, status: str, mas_acc: float | None, at_orig: float | None, at_fix: float | None, at_failed: bool) -> str:
    if issue == "healthy":
        return "HEALTHY_OK" if (mas_acc is not None and mas_acc >= 0.5) else "FAILED"
    if mas_acc is None or status == "NUMERICAL_ERROR":
        return "FAILED (NUMERICAL_ERROR)"
    if at_failed and mas_acc < 0.25:
        return "FAILED (AT also failed)"
    if at_fix is not None and at_fix >= 0.5 and mas_acc < 0.25:
        return "FAILED"
    return "SUCCESS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batches",
        nargs="+",
        default=[
            "artifacts/autotrainer_bench/mnist_batch1",
            "artifacts/autotrainer_bench/mnist_batch2",
            "artifacts/autotrainer_bench/cifar10_batch1",
            "artifacts/autotrainer_bench/cifar10_batch2",
        ],
    )
    parser.add_argument("--suite", default=r"D:\HK261\autotrainer_raw\converted\suite_manifest.json")
    parser.add_argument("--out", default="artifacts/autotrainer_bench/mnist_cifar10_20cases_summary.xlsx")
    args = parser.parse_args()

    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    by_slug = {c["slug"]: c for c in suite["cases"]}

    entries = []
    for b in args.batches:
        bdir = Path(b).resolve()
        if not bdir.exists():
            continue
        for cdir in sorted(bdir.iterdir()):
            if cdir.is_dir() and (cdir / "mas" / "state.json").exists() and cdir.name in by_slug:
                entries.append((by_slug[cdir.name], cdir / "mas"))

    wb = Workbook()
    ws = wb.active
    ws.title = "Results_20_Cases"

    headers = [
        "#",
        "Dataset",
        "Case",
        "Nhóm lỗi",
        "AT_Orig",
        "AT_Fix",
        "MAS (Lv2)",
        "vs AT_Fix",
        "Epochs",
        "Proms",
        "MAS_Result",
    ]

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    pos_fill = PatternFill("solid", fgColor="E2EFDA")
    neg_fill = PatternFill("solid", fgColor="FCE4D6")
    fail_fill = PatternFill("solid", fgColor="F8CBAD")
    fail_font = Font(bold=True, color="9C0006")
    ok_fill = PatternFill("solid", fgColor="C6EFCE")
    ok_font = Font(bold=True, color="006100")
    healthy_fill = PatternFill("solid", fgColor="D9E1F2")
    healthy_font = Font(bold=True, color="1F4E78")

    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 24

    for idx, (case, mas_dir) in enumerate(entries, 1):
        slug = case["slug"]
        conv_dir = Path(case["task_yaml"]).parent
        task = yaml.safe_load((conv_dir / "task.yaml").read_text(encoding="utf-8"))
        raw_dir = Path(case["source_h5"]).parent
        state = json.loads((mas_dir / "state.json").read_text(encoding="utf-8"))

        at_orig = _safe_float(case.get("origin_best_acc"))
        at_fix = _safe_float(case.get("autotrainer_test_acc"))
        at_failed = _at_unsolved(raw_dir)
        if at_failed and at_fix is None and at_orig is not None:
            at_fix = at_orig

        mas_acc = _safe_float(state.get("best_accuracy"))
        if mas_acc is not None and mas_acc < 0:
            mas_acc = None
        vs_fix = (mas_acc - at_fix) if (mas_acc is not None and at_fix is not None) else None
        n_prom = _count_promotions(mas_dir / "events.jsonl")
        ep_str = f"{state.get('epoch', 0)}/{task['policy']['max_epochs']}"
        mas_result = _mas_result_label(
            case["primary_issue"], state.get("status", ""), mas_acc, at_orig, at_fix, at_failed
        )

        ws.append([
            idx,
            case["dataset_dir"],
            slug,
            case["primary_issue"],
            at_orig,
            at_fix,
            mas_acc if mas_acc is not None else "ERR",
            vs_fix,
            ep_str,
            n_prom,
            mas_result,
        ])
        r_idx = idx + 1

        for col_i in (5, 6, 7, 8):
            c = ws.cell(row=r_idx, column=col_i)
            if isinstance(c.value, (int, float)):
                c.number_format = "+0.00%;-0.00%;0.00%" if col_i == 8 else "0.00%"

        if vs_fix is not None:
            ws.cell(row=r_idx, column=8).fill = pos_fill if vs_fix >= 0 else neg_fill

        res_cell = ws.cell(row=r_idx, column=11)
        res_cell.alignment = Alignment(horizontal="center")
        if mas_result.startswith("FAILED"):
            res_cell.fill = fail_fill
            res_cell.font = fail_font
        elif mas_result == "SUCCESS":
            res_cell.fill = ok_fill
            res_cell.font = ok_font
        else:
            res_cell.fill = healthy_fill
            res_cell.font = healthy_font

    for col_idx in range(1, len(headers) + 1):
        col_letter = get_column_letter(col_idx)
        max_len = max(len(str(ws.cell(row=r, column=col_idx).value or "")) for r in range(1, len(entries) + 2))
        ws.column_dimensions[col_letter].width = max(max_len + 3, 10)
    ws.freeze_panes = "D2"

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    print(f"Saved clean Excel -> {out_path}")


if __name__ == "__main__":
    main()
