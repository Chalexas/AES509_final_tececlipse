#!/usr/bin/env python
# coding: utf-8

# In[5]:


import os
os.chdir(r"C:\AES509_final_tececlipse")
print(os.getcwd())


# In[6]:


import pandas as pd

files = [
    "data/AREQ_May14.csv",
    "data/AREQ_May15.csv",
    "data/AREQ_May16.csv",
    "data/AREQ_May17.csv",
    "data/omn_parameter.txt",
]

for f in files:
    print("\n" + "="*80)
    print(f"FILE: {f}")
    print("="*80)

    try:
        # Read with no assumptions
        df_raw = pd.read_csv(f, header=None, dtype=str, engine="python")
        print("\n--- RAW READ (first 5 rows) ---")
        print(df_raw.head())

        # Print detected headers
        print("\n--- DETECTED COLUMNS ---")
        print(df_raw.columns)

        # Show first 200 characters of file
        print("\n--- FIRST 200 CHARACTERS (RAW TEXT) ---")
        with open(f, "r", encoding="utf-8", errors="replace") as fd:
            print(fd.read(200))

    except Exception as e:
        print(f"❌ ERROR reading {f}: {e}")


# In[7]:


pip install -r requirements.txt


# In[8]:


get_ipython().run_line_magic('run', 'examples/example.py')


# In[ ]:




