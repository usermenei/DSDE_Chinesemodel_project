"""Final synthesis page; independent of expensive detection and legacy tabs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from final_dashboard import main

main()
