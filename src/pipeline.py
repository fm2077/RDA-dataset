import os
import sys
import shutil
import subprocess                                                                           # use subprocess instead of runpy. runpy runs in same process so Windows doesn't release chroma sqlite file locks between itr's
import logging

logging.getLogger("httpx").setLevel(logging.WARNING)                                        # suppress HTTP request logs and DEBUG, too much noise in terminal
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)

########## Config ##########
CANDIDATES_DIR = "data/candidates"
RAW_DIR        = "data/raw"
ARCHIVED_DIR   = "data/archived"

########## Pipeline ##########
def pipeline():
    os.makedirs(ARCHIVED_DIR, exist_ok=True)
    candidates = sorted([f for f in os.listdir(CANDIDATES_DIR) if f.endswith(".pdf")])      # get list of all pdfs
    if not candidates:
        print("No PDFs found in candidates folder.")
        return
    for fname in candidates:
        print(f"\nProcessing: {fname}\n")
        shutil.move(os.path.join(CANDIDATES_DIR, fname), os.path.join(RAW_DIR, fname))      # move pdf from candidate to raw
        try:                                                                                # run pipeline in serial
            subprocess.run([sys.executable, "src/ingest.py"],    check=True)                # run as fresh process so OS releases file handles on exit
            subprocess.run([sys.executable, "src/rag_chain.py"], check=True)                # generates processed json output
            subprocess.run([sys.executable, "src/parser.py"],    check=True)                # populate XLSX dataset
        except subprocess.CalledProcessError as e:
            print(f"\nERROR: {e}")
        finally:
            dst = os.path.join(RAW_DIR, fname)
            if os.path.exists(dst):
                shutil.move(dst, os.path.join(ARCHIVED_DIR, fname))                         # move pdf to archived
                print(f"Archived: {fname}")
    print("\nPipeline complete.")

if __name__ == "__main__":
    pipeline()