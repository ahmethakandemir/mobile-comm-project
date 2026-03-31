#!/usr/bin/env python3
"""
AI-Based Network Congestion Detection
======================================
• 1 000 mock samples  (throughput, packet loss, delay, jitter, label)
• Logistic Regression & Random Forest — implemented from scratch (no ML libs)
• Dark-themed PyQt5 UI with PyQTGraph visualisations
• QThread training with live progress bar

Run:
    python main.py
"""

import sys
import os

# Add working directory to path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont
from main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    app.setApplicationName("Network Congestion Detection")

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
