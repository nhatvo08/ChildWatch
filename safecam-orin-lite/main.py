from PySide6.QtWidgets import QApplication
from src.ops.ui import Window

if __name__ == "__main__":
    app = QApplication([])
    window = Window()
    window.show()
    raise SystemExit(app.exec())
