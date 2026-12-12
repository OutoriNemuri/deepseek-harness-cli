#!/usr/bin/env python3
"""Entry point: python3 dsh.py <command>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsh.cli import main
if __name__ == "__main__":
    sys.exit(main())
