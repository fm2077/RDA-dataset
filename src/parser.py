import os
import re
import json
import openpyxl                                                                             # for Excel file manipulation
from openpyxl.styles import Font

########## Config #############
PROCESSED_DIR = "data/processed"
OUTPUT_XLSX = "data/dataset.xlsx"
KV_SAMPLE_PATH = "data/kv_sample.json"
CLASSES_PATH = "data/machine_classes.json"
BEARINGS_PATH = "data/bearings.json"
UNITS_PATH = "data/units.json"

########## Units #############
def extract_unit(value: str) -> str:
    if not re.search(r'\d', value):                                                         # if no arabic numeral in sample value, skip units
        return ""
    match = re.search(r'[a-zA-Z/]+$', value.strip())                                        # " 1000 rpm " -> "1000 rpm" -> "rpm" , only the tail end alpha part survives, i.e. the unit
    return match.group(0) if match else ""                                                  # return the string of the matched object or empty if not matched

########## Bot found check #############
# not the cleanest solution, still looking
patterns = [
    r"not found", r"not inferable", r"not explicitly", r"not provided",
    r"not mentioned", r"does not", r"no information", r"couldn't find",
    r"cannot", r"not stated", r"not specified", r"no specific", r"N/A",
    r"not applicable"
]

def not_found(text: str) -> bool:
    return any(re.search(p, text.lower()) for p in patterns)                                # return false if not found pattern isn't captured

########## Field parsers #############
def machine_class(text: str, classes: dict) -> str:
    if not_found(text):
        return ""
    for label, keywords in classes.items():
        if any(kw in text.lower() for kw in keywords):                                      # if any keyword matches the text, return its label
            return label
    return ""                                                                               # fall back

def overhung(text: str) -> str:
    if not_found(text):
        return ""    
    if any(w in text.lower() for w in ["no", "false", "0", "not", "between bearing"]):
        return "False"
    if any(w in text.lower() for w in ["yes", "true", "1", "overhung", "integrally geared", "single stage"]):
        return "True"
    return ""

def numeric(text: str) -> str:                                                              # pull the numeric value of the answer
    if not text or not_found(text):
        return ""
    numbers = re.findall(r'(\d[\d,]*(?:\.\d+)?(?:\s*[-–]\s*\d[\d,]*(?:\.\d+)?)?)\s*([a-zA-Z/]+)', text)  # capture (value, unit) pairs togethe
    return numbers[0][0].replace(",","").strip() if numbers else ""                         # return number paired with its unit

def bearing_type(text: str, bearings: dict) -> str:                                         # bearing taxonomy
    if not_found(text):
        return ""
    for label, keyword in bearings.items():
        if any(w in text.lower() for w in keyword):
            return label
    return ""

########## Unit Conversion #############
conversions = {
    "kg": ("lbs", lambda x: int(round(x*2.20462, 0))),
    "tonne": ("lbs", lambda x: int(round(x*2204.62, 0))),
    "mm": ("in", lambda x: round(x/25.4, 1)),
    "m": ("in",  lambda x: round(x*39.3701, 1)),
    "kW": ("hp",  lambda x: int(round(x*1.34102, 0))),
    "MW": ("hp",  lambda x: int(round(x*1341.02, 0))),
    "cpm": ("rpm", lambda x: int(x)),
    "Hz": ("rpm", lambda x: int(round(x*60, 0))),
    "rad/s": ("rpm", lambda x: int(round(x/2/3.1415*60, 0)))
}

def standardize(raw_text: str, aliases: dict) -> str:                                       # project all equivalent variants of same unit into a standard one
    for standard, variants in aliases.items():
        for v in sorted(variants, key=len, reverse=True):                                   # first scan the longest variants to avoid partial matches
            raw_text = re.sub(rf'(?<!\w){re.escape(v)}(?!\w)', standard, raw_text)
    return raw_text

def convert_unit(raw_text: str, target_unit: str, aliases: dict) -> str:    
    raw_text = standardize(raw_text, aliases)                                               # get the standard form of the unit                                             
    match = re.search(rf'(\d[\d,]*(?:\.\d+)?)\s*{re.escape(target_unit)}\b', raw_text)      # first look if value is already in target unit
    if match:
        return match.group(1).replace(",", "")                                              # already in target unit, no conversion needed        
    for src_unit, (dst_unit, fn) in conversions.items():                                    # if not go down the conversion path
        if dst_unit != target_unit:                                                         # only apply conversions that match the desired template
            continue
        match = re.search(rf'(\d[\d,]*(?:\.\d+)?)\s*{re.escape(src_unit)}\b', raw_text)     # find number immediately before src_unit, return both number and unit
        if match:
            try:
                return str(fn(float(match.group(1).replace(",", ""))))                      # filter the numeric part and convert it  
            except ValueError:
                continue
    return numeric(raw_text)                                                                # if already in target unit, bypass. defensive.

########## Main Parser ##########
def convert_value(raw_text: str, key: str, kv_units: dict, classes: dict, bearings: dict,
                aliases: dict) -> str:
    if not raw_text or not raw_text.strip():
        return ""
    if key == "class":
        return machine_class(raw_text, classes)
    if key == "OH":
        return overhung(raw_text)
    if key == "bearing":
        return bearing_type(raw_text, bearings)
    target_unit = kv_units.get(key, "")
    if not target_unit:                                                                     # text field with no unit (e.g. bearing type)
        return "" if not_found(raw_text) else raw_text.strip()
    return convert_unit(raw_text, target_unit, aliases)

########## Header ##########
def build_header(keys: list, kv_sample: dict) -> list:                                      # populate header row of xlsx file
    header = ["source"]                                                                     # first column is pdf source
    for k in keys:                                                                          # loop through all question-key pairs
        unit = extract_unit(str(kv_sample[k]))
        header.append(f"{k} ({unit})" if unit else k)
    return header

########## Main ##########
def parse_all():
    with open(KV_SAMPLE_PATH) as f:                                                         # load sample to get keys
        kv_sample = json.load(f)
    with open(CLASSES_PATH) as f:                                                           # load to get all machine classes
        classes = json.load(f)
    with open(BEARINGS_PATH) as f:                                                          # load bearing taxonomy
        bearings = json.load(f)
    with open(UNITS_PATH) as f:                                                             # load unit aliases
        aliases = json.load(f)
 
    keys = list(kv_sample.keys())
    kv_units = {k: extract_unit(str(v)) for k, v in kv_sample.items()}
 
    json_files = sorted([f for f in os.listdir(PROCESSED_DIR) if f.endswith(".json")])
 
    if os.path.exists(OUTPUT_XLSX):                                                         # if dataset already present, only append new sources
        wb = openpyxl.load_workbook(OUTPUT_XLSX)
        ws = wb.active
        existing_sources = {ws.cell(row=r, column=1).value for r in range(2, ws.max_row+1)} # get list of already surveyed documents
    else:
        wb = openpyxl.Workbook()                                                            # else create an excel workbook
        ws = wb.active
        ws.title = "dataset" 
        header = build_header(keys, kv_sample)
        ws.append(header)
        for cell in ws[1]:
            cell.font = Font(bold=True, name="Arial")
        existing_sources = set()
 
    # should be improved in future by adding a current source to vectorsore and identify
    # it to avoid overwriting past entries. this will avoid losing manual tweaks of dataset
    for fname in json_files:
        doc_name = os.path.splitext(fname)[0]
        if doc_name in existing_sources:                                                    # updates dataset by re-parsing existing jsons, including the current one
            for r in range(2, ws.max_row + 1):
                if ws.cell(row=r, column=1).value == doc_name:
                    ws.delete_rows(r)
                    break
            print(f"Already exists, rewriting: {doc_name}")
        with open(os.path.join(PROCESSED_DIR, fname)) as f:
            record = json.load(f)        
        row = [doc_name] + [convert_value(record.get(k, ""), k, kv_units, classes, 
                                          bearings, aliases) for k in keys]                 # first column is source
        ws.append(row)
        for cell in ws[ws.max_row]:
            cell.font = Font(name="Arial")
 
    wb.save(OUTPUT_XLSX)
    print(f"Saved dataset to {OUTPUT_XLSX}")
 
if __name__ == "__main__":
    parse_all()