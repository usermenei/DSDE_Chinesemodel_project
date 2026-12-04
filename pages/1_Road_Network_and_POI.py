"""Standalone entry point for the shared Road Network & POI dashboard."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from road_network_dashboard import main

main()
