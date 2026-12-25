"""Five complete test discoveries. Stop at the first failed or skipped test."""
import os
import sys
import unittest
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["YOLO_OFFLINE"] = "true"
os.chdir(Path(__file__).resolve().parent)


def verify():
    from PySide6.QtWidgets import QApplication
    errors = []

    def unhandled(kind,error,tb):
        errors.append(error)
        sys.__excepthook__(kind,error,tb)

    # Qt forwards exceptions from slots to sys.excepthook outside unittest.
    sys.excepthook = unhandled
    for number in range(1, 6):
        suite = unittest.TestLoader().discover("tests")
        result = unittest.TextTestRunner(verbosity=0, stream=sys.stdout).run(suite)
        if QApplication.instance():
            QApplication.processEvents()
        if errors or not result.testsRun or not result.wasSuccessful() or result.skipped:
            raise SystemExit(1)
        print(f"PASS {number}/5 · {result.testsRun} tests", flush=True)


if __name__ == "__main__":
    verify()
