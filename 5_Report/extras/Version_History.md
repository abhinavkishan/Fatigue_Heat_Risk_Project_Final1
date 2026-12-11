# Version history

| Stage | Files | What changed |
|---|---|---|
| Overview slide A / B | `Overview_Slide_A.pptx`, `Overview_Slide_B.pptx` | One-slide "conventional vs this system" comparison. A says "Forecasts risk 15–60 min ahead"; B says "Predicts risk trajectory … (LSTM/TCN)". |
| Dossier | `Fatigue_Heat_Risk_Dossier_OnePage.pdf` | One-page system dossier: inputs/outputs, data sources, guidelines per step, architecture, test matrices, deployment, requirements, privacy. |
| Dashboard v1 | `fatigue_risk_demo_v1.html`, `Fatigue_Heat_Risk_Demo_Summary.docx` | One generated shift (seed 8, W001); maps, playback, vitals, strain, 6-shift history; if/else risk card. |
| Deck v1 | `Fatigue_Heat_Risk_Deck_v1.pptx` | 7 slides: problem, prior art, architecture, synthetic data, validity, references. |
| Deck v2 | `Fatigue_Heat_Risk_Deck_v2.pptx` | Adds dashboard walkthrough and Case 1 slides (10 slides). |
| Dashboard v3 | `fatigue_risk_demo_v3.html` | Three real cases (Safe / Fatigued / Critical); cited ACGIH ceiling 180 − age. |
| Project page | `Project_Page_Fatigue_Heat_Risk.docx` | Layer 1/2/3 framing and system-context figure. |
| Dashboard v4 | `fatigue_risk_demo_v4.html`, `change_logs/Features_Added_v4.txt` | 27 features: forecast + SHAP stand-ins, conventional vs predictive, recommendations, recovery hold, personal baseline, timeline, chart, accessibility, dark mode. |
| Dashboard v5 (final) | `fatigue_risk_demo_v5.html`, `change_logs/Features_Added_v5.txt` | Trained TCN and GBM + SHAP, in-page generator, held-out results panel. |
| Final deck | `Fatigue_Heat_Risk_Final_Deck.pptx` | Deck v2 + 10 new slides on v5 (cases 2–3, TCN, early warning, SHAP, baseline/generator, journey, limits, conclusion, methods references). "LSTM/TCN" corrected to "TCN". |
