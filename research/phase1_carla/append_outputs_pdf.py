"""Build a compact CSV output appendix with Chrome, then merge it with the report."""

from __future__ import annotations

import csv
import html
import shutil
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "output" / "pdf" / "phase1_report_and_outputs.pdf"
APPENDIX_HTML = HERE / "logs" / "phase1_outputs_appendix.html"
APPENDIX_PDF = HERE / "logs" / "phase1_outputs_appendix.pdf"
BROWSER = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def table(title: str, rows: list[list[str]]) -> str:
    if not rows:
        return ""
    head = "".join(f"<th>{html.escape(x)}</th>" for x in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in row)
                   + "</tr>" for row in rows[1:])
    return f"<h2>{html.escape(title)}</h2><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def csv_rows(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.reader(stream))


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    density = csv_rows(HERE / "results" / "p1_2_density" / "density_summary.csv")
    density_rows = [["Density", "Runs", "Decisions/s", "Episode wall (s)", "Spawn (s)",
                     "Spawned/req", "Spawn fails", "Pool 3+ (%)", "With bg (%)", "Max pool",
                     "CAV-bg coll.", "BG coll.", "Cleanup"]]
    for r in density[1:]:
        density_rows.append([r[0], r[1], f"{float(r[2]):.2f}", f"{float(r[4]):.2f}",
            f"{float(r[5]):.3f}", f"{int(r[7])}/{int(r[8])}", r[9], f"{float(r[10]):.1f}",
            f"{float(r[12]):.1f}", r[13], r[14], r[15], r[16]])

    baseline = csv_rows(HERE / "results" / "p1_1_baseline" / "episodes.csv")
    baseline_rows = [["Seed", "Steps", "Episode wall (s)", "Decisions/s", "Mean step (ms)",
                      "P95 step (ms)", "Ending", "Pool 3+ (%)"]]
    for r in baseline[1:]:
        baseline_rows.append([r[0], r[1], f"{float(r[5]):.2f}", f"{float(r[6]):.2f}",
            f"{float(r[7]):.2f}", f"{float(r[8]):.2f}", r[9], f"{float(r[10]):.1f}"])

    costs = csv_rows(HERE / "results" / "p1_3_road_features" / "feature_costs.csv")
    cost_rows = [["Measurement", "N", "Mean (ms)", "P50 (ms)", "P95 (ms)", "Max (ms)"]]
    for r in costs[1:]:
        cost_rows.append([r[0], r[1], *(f"{float(x):.4f}" for x in r[2:6])])

    content = "".join([table("P1.2 density summary", density_rows),
                       table("P1.1 baseline run outputs", baseline_rows),
                       table("P1.3 road feature and observation query costs", cost_rows),
                       "<p class='note'>These tables are generated from the phase one result CSVs. "
                       "The report pages preceding this appendix include the five result figures.</p>"])
    APPENDIX_HTML.write_text("""<!doctype html><html><head><meta charset='utf-8'><title>Phase 1 outputs</title>
<style>@page{size:A4 landscape;margin:12mm}body{font:9pt 'Segoe UI',Arial;color:#1b1b1b}h2{font-size:14pt;color:#123a5c;margin:18pt 0 6pt;border-bottom:1px solid #c9d6e2;padding-bottom:3pt;page-break-after:avoid}table{border-collapse:collapse;width:100%;margin-bottom:14pt;page-break-inside:auto}thead{display:table-header-group}tr{page-break-inside:avoid}th,td{border:.5pt solid #aab7c4;padding:4pt;text-align:left;vertical-align:top;font-size:7.5pt;overflow-wrap:anywhere}th{background:#123a5c;color:white}tbody tr:nth-child(even){background:#f2f5f8}.note{color:#526171;margin-top:12pt}</style>
</head><body><h1>Phase 1 outputs</h1><p>Raw experiment result summaries from <code>research/phase1_carla/results/</code>.</p>""" + content + "</body></html>", encoding="utf-8")

    profile = Path(tempfile.mkdtemp(prefix="phase1-pdf-chrome-"))
    try:
        result = subprocess.run([str(BROWSER), "--headless=new", "--disable-gpu", "--no-sandbox",
            "--no-pdf-header-footer", f"--user-data-dir={profile}",
            f"--print-to-pdf={APPENDIX_PDF}", APPENDIX_HTML.as_uri()],
            capture_output=True, text=True, timeout=180)
        if not APPENDIX_PDF.is_file():
            raise RuntimeError(result.stderr[-2000:] or "Chrome did not produce the appendix PDF")
    finally:
        shutil.rmtree(profile, ignore_errors=True)

    writer = PdfWriter()
    for source in (HERE / "phase1_report.pdf", APPENDIX_PDF):
        for page in PdfReader(str(source)).pages:
            writer.add_page(page)
    writer.add_metadata({"/Title": "Phase 1 report and outputs",
                         "/Subject": "CARLA Phase 1 report with result summaries"})
    with OUT.open("wb") as stream:
        writer.write(stream)
    print(f"Wrote {OUT} ({len(writer.pages)} pages)")


if __name__ == "__main__":
    main()
