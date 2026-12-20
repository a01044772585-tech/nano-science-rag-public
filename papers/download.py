"""Run the same downloader used by the local web application."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    src = Path(__file__).resolve().parents[1] / 'Scientific_PDF_Cleaner_v2.1.3_Source'
    runpy.run_path(str(src / 'src/chiral_rag/originals.py'), run_name='__main__')
