# TEC Eclipse Analysis Module — AES 509 Final Project

This project provides a **modular, reusable Python toolkit** for analyzing
GNSS-derived **Total Electron Content (TEC)** variations during the
**15–16 May 2022 total lunar eclipse**.

The module is designed following **scientific programming best practices**
with full NumPy-style documentation, modular functions, and reproducible
examples.

---

## ✅ Features

The toolkit supports:

- ✅ TEC cleaning and preprocessing  
- ✅ Quiet-day vs eclipse-day comparison  
- ✅ ΔTEC (%) disturbance calculation  
- ✅ Z-score normalized TEC (ZTEC)  
- ✅ ROTI and dTEC/dt computation  
- ✅ Multi-station TEC visualization  
- ✅ Solar wind / geomagnetic coupling using OMNI data  
- ✅ Stacked OMNI parameter plotting during eclipse intervals  

The code is structured as a **reusable Python module** (`tececlipse`)
plus a fully reproducible **example script** in the `examples/` folder.

---

## 📁 Folder Structure

```text
AES509_final_tececlipse/
│
├── tececlipse/
│   ├── __init__.py       # Package interface
│   ├── tec_tools.py      # Core scientific analysis module
│
├── examples/
│   ├── example.py        # Fully working example using the module
│   ├── example_output/   # All saved PNG figures
│
├── data/
│   ├── AREQ_May14.csv
│   ├── AREQ_May15.csv
│   ├── AREQ_May16.csv
│   ├── AREQ_May17.csv
│   ├── (same for BOGT, CORD, SANT)
│   ├── omn_parameter.txt
│
├── README.md
├── requirements.txt
├── LICENSE.txt
└── .gitignore
