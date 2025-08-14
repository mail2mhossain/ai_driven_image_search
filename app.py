

import os
import sys
from typing import List, Dict, Optional, Tuple

from PyQt5 import QtCore, QtGui, QtWidgets


# -----------------------------
# Image viewer (draws bbox)
# -----------------------------
class ImageViewer(QtWidgets.QWidget):
    """
    Displays an image and (optionally) a green bounding box: (x, y, w, h) in original image pixels.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = QtGui.QPixmap()
        self._bbox: Optional[Tuple[int, int, int, int]] = None
        self.setMinimumSize(420, 320)
        self.setAutoFillBackground(False)

    def set_image(self, path: str):
        self._pixmap = QtGui.QPixmap(path)
        self.update()

    def set_bbox(self, bbox: Optional[Tuple[int, int, int, int]]):
        self._bbox = bbox
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        # Background
        painter.fillRect(self.rect(), QtGui.QColor("#1e1e1e"))

        if self._pixmap.isNull():
            painter.setPen(QtGui.QPen(QtGui.QColor("#aaaaaa")))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "No image")
            return

        # Scale image to fit the widget
        widget_w, widget_h = self.width(), self.height()
        img_w, img_h = self._pixmap.width(), self._pixmap.height()
        scale = min(widget_w / img_w, widget_h / img_h)
        draw_w, draw_h = int(img_w * scale), int(img_h * scale)
        x0, y0 = (widget_w - draw_w) // 2, (widget_h - draw_h) // 2

        target_rect = QtCore.QRect(x0, y0, draw_w, draw_h)
        painter.drawPixmap(target_rect, self._pixmap)

        # Draw bounding box if provided
        if self._bbox:
            bx, by, bw, bh = self._bbox
            sx = x0 + int(bx * scale)
            sy = y0 + int(by * scale)
            sw = int(bw * scale)
            sh = int(bh * scale)

            pen = QtGui.QPen(QtGui.QColor(0, 255, 0))
            pen.setWidth(3)
            painter.setPen(pen)
            painter.drawRect(sx, sy, sw, sh)


# -----------------------------
# Search By Text Tab (UI only)
# -----------------------------
class SearchByTextTab(QtWidgets.QWidget):
    """
    UI for text search.
    Emits: searchRequested(str)
    Accepts results via: set_results(List[Dict])
      where each dict has:
        - "image_path": str
        - "bounding_box": Optional[Tuple[int,int,int,int]]
    """
    searchRequested = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)

        # Inputs
        self.query_edit = QtWidgets.QLineEdit()
        self.query_edit.setPlaceholderText("Type your query (e.g., 'red car', 'sunset beach')")

        self.search_btn = QtWidgets.QPushButton("Search")
        self.search_btn.clicked.connect(self._emit_search)

        # Results list + viewer
        self.results_list = QtWidgets.QListWidget()
        self.results_list.itemSelectionChanged.connect(self._on_item_selected)

        self.viewer = ImageViewer()

        # Layout
        top_row = QtWidgets.QHBoxLayout()
        top_row.addWidget(self.query_edit, 1)
        top_row.addWidget(self.search_btn)

        left_col = QtWidgets.QWidget()
        left_lay = QtWidgets.QVBoxLayout(left_col)
        left_lay.addWidget(QtWidgets.QLabel("Results"), 0)
        left_lay.addWidget(self.results_list, 1)

        right_col = QtWidgets.QWidget()
        right_lay = QtWidgets.QVBoxLayout(right_col)
        right_lay.addWidget(QtWidgets.QLabel("Preview"), 0)
        right_lay.addWidget(self.viewer, 1)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(left_col)
        splitter.addWidget(right_col)
        splitter.setSizes([300, 700])

        main = QtWidgets.QVBoxLayout(self)
        main.addLayout(top_row)
        main.addWidget(splitter, 1)

        # Internal store of last results
        self._last_results: List[Dict] = []

    def _emit_search(self):
        q = self.query_edit.text().strip()
        if not q:
            QtWidgets.QMessageBox.information(self, "Info", "Please type a search query.")
            return
        self.searchRequested.emit(q)

    def set_results(self, results: List[Dict]):
        """
        UI method for backend to inject results:
          results = [{"image_path": "...", "bounding_box": (x,y,w,h) or None}, ...]
        """
        self._last_results = results or []
        self.results_list.clear()
        for r in self._last_results:
            self.results_list.addItem(r.get("image_path", ""))

        # Auto select first for quick feedback
        if self._last_results:
            self.results_list.setCurrentRow(0)

    def _on_item_selected(self):
        items = self.results_list.selectedItems()
        if not items:
            return
        idx = self.results_list.row(items[0])
        if 0 <= idx < len(self._last_results):
            rec = self._last_results[idx]
            path = rec.get("image_path", "")
            bbox = rec.get("bounding_box")
            if path and os.path.exists(path):
                self.viewer.set_image(path)
                self.viewer.set_bbox(bbox)
            else:
                # Still show the path even if not found, but clear the image
                self.viewer.set_image("")  # clears
                self.viewer.set_bbox(None)
                QtWidgets.QMessageBox.warning(self, "Missing file", f"File not found:\n{path}")


# -----------------------------
# Search By Image Tab (UI only)
# -----------------------------
class SearchByImageTab(QtWidgets.QWidget):
    """
    UI for image-based search.
    Emits: searchRequested(str) with the selected image path
    Accepts results via: set_results(List[Dict]) same shape as text tab.
    """
    searchRequested = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.path_edit = QtWidgets.QLineEdit()
        self.path_edit.setPlaceholderText("Choose an image to search with...")
        self.path_edit.setReadOnly(True)

        self.browse_btn = QtWidgets.QPushButton("Browse…")
        self.browse_btn.clicked.connect(self._pick_file)

        self.search_btn = QtWidgets.QPushButton("Search")
        self.search_btn.clicked.connect(self._emit_search)

        self.results_list = QtWidgets.QListWidget()
        self.results_list.itemSelectionChanged.connect(self._on_item_selected)

        self.viewer = ImageViewer()

        # Layout
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.path_edit, 1)
        row.addWidget(self.browse_btn)
        row.addWidget(self.search_btn)

        left_col = QtWidgets.QWidget()
        left_lay = QtWidgets.QVBoxLayout(left_col)
        left_lay.addWidget(QtWidgets.QLabel("Results"))
        left_lay.addWidget(self.results_list, 1)

        right_col = QtWidgets.QWidget()
        right_lay = QtWidgets.QVBoxLayout(right_col)
        right_lay.addWidget(QtWidgets.QLabel("Preview"))
        right_lay.addWidget(self.viewer, 1)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(left_col)
        splitter.addWidget(right_col)
        splitter.setSizes([300, 700])

        main = QtWidgets.QVBoxLayout(self)
        main.addLayout(row)
        main.addWidget(splitter, 1)

        self._last_results: List[Dict] = []

    def _pick_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Choose Image", "", "Images (*.jpg *.jpeg *.png *.bmp *.webp)"
        )
        if path:
            self.path_edit.setText(path)

    def _emit_search(self):
        path = self.path_edit.text().strip()
        if not path:
            QtWidgets.QMessageBox.information(self, "Info", "Please choose an image file.")
            return
        if not os.path.exists(path):
            QtWidgets.QMessageBox.warning(self, "Warning", "Selected file does not exist.")
            return
        self.searchRequested.emit(path)

    def set_results(self, results: List[Dict]):
        self._last_results = results or []
        self.results_list.clear()
        for r in self._last_results:
            self.results_list.addItem(r.get("image_path", ""))

        if self._last_results:
            self.results_list.setCurrentRow(0)

    def _on_item_selected(self):
        items = self.results_list.selectedItems()
        if not items:
            return
        idx = self.results_list.row(items[0])
        if 0 <= idx < len(self._last_results):
            rec = self._last_results[idx]
            path = rec.get("image_path", "")
            bbox = rec.get("bounding_box")
            if path and os.path.exists(path):
                self.viewer.set_image(path)
                self.viewer.set_bbox(bbox)
            else:
                self.viewer.set_image("")
                self.viewer.set_bbox(None)
                QtWidgets.QMessageBox.warning(self, "Missing file", f"File not found:\n{path}")


# -----------------------------
# Embedding & Indexing Tab (UI only)
# -----------------------------
class IndexingTab(QtWidgets.QWidget):
    """
    UI for folder selection and "Process".
    Emits: processRequested(str) with the folder path.
    Backend should handle traversal + progress, and call:
      - update_progress(max_value, value)
      - log_message(text)
      - done()
    """
    processRequested = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.folder_edit = QtWidgets.QLineEdit()
        self.folder_edit.setPlaceholderText("Pick a folder that contains images…")
        self.folder_edit.setReadOnly(True)

        self.browse_btn = QtWidgets.QPushButton("Browse…")
        self.browse_btn.clicked.connect(self._pick_folder)

        self.process_btn = QtWidgets.QPushButton("Process")
        self.process_btn.clicked.connect(self._emit_process)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setMinimum(0)
        self.progress.setValue(0)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)

        # Layout
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.folder_edit, 1)
        row.addWidget(self.browse_btn)
        row.addWidget(self.process_btn)

        main = QtWidgets.QVBoxLayout(self)
        main.addLayout(row)
        main.addWidget(self.progress)
        main.addWidget(self.log, 1)

    def _pick_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose Folder")
        if path:
            self.folder_edit.setText(path)

    def _emit_process(self):
        folder = self.folder_edit.text().strip()
        if not folder:
            QtWidgets.QMessageBox.information(self, "Info", "Please choose a folder.")
            return
        if not os.path.isdir(folder):
            QtWidgets.QMessageBox.warning(self, "Warning", "Selected folder is not valid.")
            return
        self.processRequested.emit(folder)

    # --- Methods backend can call to update UI ---
    def update_progress(self, maximum: int, value: int):
        self.progress.setMaximum(maximum)
        self.progress.setValue(value)
        QtWidgets.QApplication.processEvents()

    def log_message(self, text: str):
        self.log.appendPlainText(text)
        QtWidgets.QApplication.processEvents()

    def done(self, message: str = "Processing complete!"):
        QtWidgets.QMessageBox.information(self, "Done", message)


# -----------------------------
# Main window (UI wiring only)
# -----------------------------
class MainWindow(QtWidgets.QMainWindow):
    """
    Builds the 3-tab UI and exposes the tab widgets so you can connect signals
    to your real backend functions from here (or externally).
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI-Driven Image Search")
        self.resize(1000, 650)

        self.text_tab = SearchByTextTab()
        self.image_tab = SearchByImageTab()
        self.index_tab = IndexingTab()

        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self.text_tab, "Search By Text")
        tabs.addTab(self.image_tab, "Search By Image")
        tabs.addTab(self.index_tab, "Embedding & Indexing")
        self.setCentralWidget(tabs)

        # Default "not connected" handlers so buttons do something user-friendly
        self.text_tab.searchRequested.connect(self._not_connected_text)
        self.image_tab.searchRequested.connect(self._not_connected_image)
        self.index_tab.processRequested.connect(self._not_connected_process)

        # Optional: minimal dark-ish palette
        # self._apply_basic_palette()

    # --- Replace these connections with your real backend wiring ---
    def _not_connected_text(self, query: str):
        QtWidgets.QMessageBox.information(
            self, "Search By Text",
            "No backend connected.\n\n"
            "Connect: text_tab.searchRequested.connect(your_search_by_text)\n"
            "Then call: text_tab.set_results([...])"
        )

    def _not_connected_image(self, path: str):
        QtWidgets.QMessageBox.information(
            self, "Search By Image",
            "No backend connected.\n\n"
            "Connect: image_tab.searchRequested.connect(your_search_by_image)\n"
            "Then call: image_tab.set_results([...])"
        )

    def _not_connected_process(self, folder: str):
        QtWidgets.QMessageBox.information(
            self, "Embedding & Indexing",
            "No backend connected.\n\n"
            "Connect: index_tab.processRequested.connect(your_process_folder)\n"
            "During processing, call:\n"
            "  index_tab.update_progress(max, value)\n"
            "  index_tab.log_message('...')\n"
            "Finish with: index_tab.done()"
        )

    def _apply_basic_palette(self):
        palette = self.palette()
        palette.setColor(QtGui.QPalette.Window, QtGui.QColor("#121212"))
        palette.setColor(QtGui.QPalette.Base, QtGui.QColor("#1e1e1e"))
        palette.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor("#2a2a2a"))
        palette.setColor(QtGui.QPalette.Text, QtGui.QColor("#e0e0e0"))
        palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor("#e0e0e0"))
        palette.setColor(QtGui.QPalette.Button, QtGui.QColor("#2a2a2a"))
        palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor("#e0e0e0"))
        self.setPalette(palette)


# -----------------------------
# main (run app)
# -----------------------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
