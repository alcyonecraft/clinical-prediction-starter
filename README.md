# Alcyone Clinical Prediction Model Starter (Free MIT Edition)

Print-calibrated **Calibration Curve** (with bootstrap 95% CI, Brier score, slope, and CITL) and **Decision Curve Analysis (DCA)** templates in pure **Python (Matplotlib + NumPy)** and **pure R (`ggplot2`)**—zero fragile `rms` or `rmda` dependency breaks.

![Clinical Prediction TRIPOD Validation Panel](assets/04_clinical_impact_and_panel.png)

## Quickstart

```bash
pip install -r requirements.txt
python3 01_calibration_curve.py
python3 02_decision_curve_dca.py
# Optional R ggplot2 dual panel:
Rscript r/01_calibration_and_dca.R
```

Outputs are saved to `examples/` as **400 dpi PNG** and **TrueType vector PDF** (`pdf.fonttype = 42`).

## Full Clinical Prediction Plotting Kit (Python + R)

Need the complete **Static Points Nomogram** (`03_clinical_nomogram.py`), **2x2 TRIPOD Validation Panel** (`04_clinical_impact_and_panel.py`), **Clinical Impact Curve per 1,000 patients** (Python + R), and Lab multi-seat licensing?

- **Alcyone Clinical Prediction Kit**: https://alcyonecraft.gumroad.com/l/clinical-prediction-kit?utm_source=github&utm_medium=readme&utm_campaign=a9_starter
- **Complete Researcher Suite Bundle**: https://alcyonecraft.gumroad.com/l/complete-researcher-suite?utm_source=github&utm_medium=readme&utm_campaign=a9_bundle
- **Free 6-in-1 Browser QA Tools (BibTeX Retraction Check, Three-Line Tables, Print DPI & Colorblindness QA)**: https://alcyonecraft.github.io/tools.html?utm_source=github&utm_medium=readme&utm_campaign=a9_tools
- Use code **`GITHUB20`** at checkout for an extra **20% off** (`LAUNCH20` also active).
