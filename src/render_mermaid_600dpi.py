"""
render_mermaid_600dpi.py
Renders Figure 1 (Framework Pipeline) and Optional Figure 6 (Leakage-Audit Task Design)
as balanced hybrid Horizontal + Vertical flowcharts fitting A4 page layout cleanly at 600 DPI.
"""

import os
from PIL import Image
from playwright.sync_api import sync_playwright

FIG_DIR = r"C:\Users\laska\Downloads\Ajay Research\copd\figures"
os.makedirs(FIG_DIR, exist_ok=True)


def fig1_hybrid_svg() -> str:
    # Balanced 3-row H+V snake flowchart (11 nodes A..K) for A4: 6.40 x 3.40 in => 3840 x 2040 px @ 600 DPI (viewBox 1280 x 680)
    W, H = 1280, 680
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    p.append("""
    <defs>
      <style>
        .data { fill: #EBF4FF; stroke: #1E4E8C; stroke-width: 2.0; }
        .audit { fill: #FFF8E6; stroke: #B7791F; stroke-width: 2.0; }
        .proc { fill: #E6F4EE; stroke: #1B6B4A; stroke-width: 2.0; }
        .eval { fill: #F3EEFF; stroke: #553C9A; stroke-width: 2.0; }
        .cds  { fill: #EDF2F7; stroke: #2D3748; stroke-width: 2.0; }
        .line { fill: none; stroke: #2D3748; stroke-width: 2.2; stroke-linejoin: round; stroke-linecap: round; }
        .tb { font-family: Arial, Helvetica, sans-serif; font-size: 15px; font-weight: bold; fill: #102A43; text-anchor: middle; }
        .sub { font-family: Arial, Helvetica, sans-serif; font-size: 13px; fill: #334E68; text-anchor: middle; }
      </style>
      <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#2D3748"/>
      </marker>
    </defs>
    <rect width="100%" height="100%" fill="#FFFFFF"/>
    """)

    def box(x, y, w, h, title, subs, cls="data"):
        p.append(f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="10" ry="10"/>')
        cx = x + w / 2
        lines = [(title, "tb")] + [(s, "sub") for s in subs]
        lh = 21
        sy = y + h / 2 - (len(lines) - 1) * lh / 2 + 5
        for i, (txt, st) in enumerate(lines):
            p.append(f'<text class="{st}" x="{cx}" y="{sy + i * lh}">{txt}</text>')

    # Row 1 (Left -> Right): A -> B -> C -> D
    box(24,  28, 272, 118, "1. NHANES 2007–2012", ("DEMO, BMX, SMQ, RDQ,", "CDQ, MCQ, SPX"), cls="data")
    box(344, 28, 272, 118, "2. Merge by SEQN", ("Adults aged 40–79,", "acceptable spirometry"), cls="data")
    box(664, 28, 272, 118, "3. Label definition", ("FEV1/FVC < 0.70,", "GOLD grades 1–4"), cls="data")
    box(984, 28, 272, 118, "4. Feature audit", ("Leakage control:", "T1 / T2 / T3a / T3b"), cls="audit")

    # Row 2 (Right -> Left): E <- F <- G <- H (Wait: D drops to E on right, then E -> F -> G -> H leftwards)
    box(984, 272, 272, 118, "5. Participant-level split", ("80/20 stratified +", "cross-cycle (2011–2012)"), cls="proc")
    box(664, 272, 272, 118, "6. Fold-contained prep.", ("Median/mode impute,", "scale, derived features"), cls="proc")
    box(344, 272, 272, 118, "7. Five model families", ("LR, RF, XGBoost,", "SVM-RBF, PyTorch MLP"), cls="proc")
    box(24,  272, 272, 118, "8. Hyperparameter tuning", ("Randomised search,", "5-fold stratified CV"), cls="proc")

    # Row 3 (Left -> Right): I -> J -> K
    box(24,  520, 380, 122, "9. Internal & external evaluation", ("AUROC, AUPRC, QWK, Brier,", "1000× bootstrap CI, isotonic cal."), cls="eval")
    box(450, 520, 380, 122, "10. Explainability analysis", ("SHAP TreeExplainer, LIME", "agreement, bootstrap stability"), cls="eval")
    box(876, 520, 380, 122, "11. Streamlit CDS prototype", ("Calibrated risk gauge, GOLD grade,", "SHAP waterfall (non-diagnostic)"), cls="cds")

    # Edges Row 1
    p.append('<path class="line" d="M 296,87 L 342,87" marker-end="url(#arr)"/>')
    p.append('<path class="line" d="M 616,87 L 662,87" marker-end="url(#arr)"/>')
    p.append('<path class="line" d="M 936,87 L 982,87" marker-end="url(#arr)"/>')
    # Vertical turn D -> E
    p.append('<path class="line" d="M 1120,146 L 1120,270" marker-end="url(#arr)"/>')
    # Edges Row 2 (Right -> Left)
    p.append('<path class="line" d="M 984,331 L 938,331" marker-end="url(#arr)"/>')
    p.append('<path class="line" d="M 664,331 L 618,331" marker-end="url(#arr)"/>')
    p.append('<path class="line" d="M 344,331 L 298,331" marker-end="url(#arr)"/>')
    # Vertical turn H -> I
    p.append('<path class="line" d="M 160,390 L 160,518" marker-end="url(#arr)"/>')
    # Edges Row 3 (Left -> Right)
    p.append('<path class="line" d="M 404,581 L 448,581" marker-end="url(#arr)"/>')
    p.append('<path class="line" d="M 830,581 L 874,581" marker-end="url(#arr)"/>')

    p.append('</svg>')
    return "\n".join(p)


def fig6_task_design_svg() -> str:
    # Balanced H+V diagram for Optional Fig. 6 (Leakage-audit task design): 6.20 x 3.10 in => 3720 x 1860 px @ 600 DPI (viewBox 1240 x 620)
    W, H = 1240, 620
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    p.append("""
    <defs>
      <style>
        .src  { fill: #EBF4FF; stroke: #1E4E8C; stroke-width: 2.0; }
        .t1   { fill: #E6F4EE; stroke: #1B6B4A; stroke-width: 2.0; }
        .t2   { fill: #FFF8E6; stroke: #B7791F; stroke-width: 2.0; }
        .t3   { fill: #F3EEFF; stroke: #553C9A; stroke-width: 2.0; }
        .out  { fill: #EDF2F7; stroke: #2D3748; stroke-width: 2.0; }
        .line { fill: none; stroke: #2D3748; stroke-width: 2.2; stroke-linejoin: round; }
        .tb { font-family: Arial, Helvetica, sans-serif; font-size: 15.5px; font-weight: bold; fill: #102A43; text-anchor: middle; }
        .sub { font-family: Arial, Helvetica, sans-serif; font-size: 13.5px; fill: #334E68; text-anchor: middle; }
      </style>
      <marker id="arr6" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
        <path d="M 0 1 L 9 5 L 0 9 z" fill="#2D3748"/>
      </marker>
    </defs>
    <rect width="100%" height="100%" fill="#FFFFFF"/>
    """)

    def box(x, y, w, h, title, subs, cls="src"):
        p.append(f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="10" ry="10"/>')
        cx = x + w / 2
        lines = [(title, "tb")] + [(s, "sub") for s in subs]
        lh = 22
        sy = y + h / 2 - (len(lines) - 1) * lh / 2 + 5
        for i, (txt, st) in enumerate(lines):
            p.append(f'<text class="{st}" x="{cx}" y="{sy + i * lh}">{txt}</text>')

    # Left: All NHANES variables -> Middle 3 branches (T1, T2, T3a/b) -> Right 2 outcomes (Obstruction, GOLD 1-4)
    box(24, 232, 260, 156, "All NHANES variables", ("Demographics, BMI,", "smoking, symptoms,", "MCQ, spirometry (SPX)"), cls="src")

    box(386, 36,  390, 140, "T1: Screening (Main)", ("No spirometry inputs;", "prior diagnosis excluded (ablation)"), cls="t1")
    box(386, 240, 390, 140, "T2: Severity full PFT", ("Includes FEV1, FVC, FEV1/FVC;", "deterministic sanity check only"), cls="t2")
    box(386, 444, 390, 140, "T3a / T3b: Severity reduced", ("No FEV1 or FEV1/FVC;", "T3a with FVC % pred vs. T3b clinical only"), cls="t3")

    box(890, 48,  320, 116, "Binary outcome", ("Airflow obstruction (yes/no):", "FEV1/FVC < 0.70"), cls="out")
    box(890, 342, 320, 140, "Ordinal outcome", ("GOLD severity grades 1–4", "among obstructed participants"), cls="out")

    # Left -> Middle
    p.append('<path class="line" d="M 284,270 L 336,270 L 336,106 L 384,106" marker-end="url(#arr6)"/>')
    p.append('<path class="line" d="M 284,310 L 384,310" marker-end="url(#arr6)"/>')
    p.append('<path class="line" d="M 284,350 L 336,350 L 336,514 L 384,514" marker-end="url(#arr6)"/>')

    # Middle -> Right
    p.append('<path class="line" d="M 776,106 L 888,106" marker-end="url(#arr6)"/>')
    p.append('<path class="line" d="M 776,310 L 832,310 L 832,388 L 888,388" marker-end="url(#arr6)"/>')
    p.append('<path class="line" d="M 776,514 L 832,514 L 832,436 L 888,436" marker-end="url(#arr6)"/>')

    p.append('</svg>')
    return "\n".join(p)


def main():
    specs = [
        ("fig1_framework", fig1_hybrid_svg(), 3840, 2040),
        ("fig6_task_design", fig6_task_design_svg(), 3720, 1860),
    ]
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for name, svg_str, tw, th in specs:
            svg_p = os.path.join(FIG_DIR, f"{name}.svg")
            with open(svg_p, "w", encoding="utf-8") as sf:
                sf.write(svg_str)
            html_p = os.path.join(FIG_DIR, f"_tmp_{name}.html")
            with open(html_p, "w", encoding="utf-8") as hf:
                hf.write(f'<!DOCTYPE html><html><body style="margin:0;padding:0;background:#fff;"><div id="w" style="display:inline-block;">{svg_str}</div></body></html>')
            page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=4)
            page.goto("file:///" + html_p.replace("\\", "/"))
            raw_p = os.path.join(FIG_DIR, f"_raw_{name}.png")
            page.locator("#w svg").screenshot(path=raw_p)
            page.close()
            os.remove(html_p)
            im = Image.open(raw_p)
            if im.size != (tw, th):
                im = im.resize((tw, th), Image.Resampling.LANCZOS)
            out_p = os.path.join(FIG_DIR, f"{name}_600dpi.png")
            im.save(out_p, format="PNG", dpi=(600, 600))
            os.remove(raw_p)
            print(f"[+] {out_p}: {im.size}, dpi=600x600")
        browser.close()


if __name__ == "__main__":
    main()
