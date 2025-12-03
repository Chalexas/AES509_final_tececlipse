# TEC Eclipse Analysis Module — AES 509 Final Project

This project provides a modular Python toolkit for analyzing
GNSS-derived **Total Electron Content (TEC)** during the
**15–16 May 2022 total lunar eclipse**, including:

- TEC cleaning and preprocessing  
- Quiet-day vs eclipse-day comparison  
- ΔTEC (%) disturbance calculation  
- Z-score normalized TEC (ZTEC)  
- Multi-station TEC plots  
- Solar wind / geomagnetic coupling with OMNI data  
- Correlation and cross-correlation analysis  

The code is structured as a **reusable module** (package: `tececlipse`)
plus an **example script** in the `examples/` folder.

---

## 1. Folder Structure

The project is organized as:

```text
AES509_final_tececlipse/
│
├── tececlipse/
│   ├── __init__.py       # Makes this a Python package
│   ├── tec_tools.py      # Main analysis module
│
├── examples/
│   ├── example.py        # Example using the module
│   ├── example_output/   # PNG figures saved by example.py
│
├── data/
│   ├── areqecli.txt      # Eclipse-day TEC for AREQ
│   ├── areqquit.txt      # Quiet-day TEC for AREQ
│   ├── omn_parameter.txt # OMNI solar wind / geomagnetic parameters
│
├── README.md             # This file (project description & how-to)
├── requirements.txt      # Python dependencies
├── LICENSE.txt           # License (MIT)
└── .gitignore            # Optional, for git hygiene
