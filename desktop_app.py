

import os
import sys
from typing import List, Dict, Optional, Tuple

from PyQt5 import QtCore, QtGui, QtWidgets
from embedding_n_indexing.execute_workflow import process_images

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
    processRequested = QtCore.pyqtSignal(str)
    cancelRequested  = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.folder_edit = QtWidgets.QLineEdit()
        self.folder_edit.setPlaceholderText("Pick a folder that contains images…")
        self.folder_edit.setReadOnly(True)

        self.browse_btn  = QtWidgets.QPushButton("Browse…")
        self.process_btn = QtWidgets.QPushButton("Process")
        self.cancel_btn  = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)

        self.browse_btn.clicked.connect(self._pick_folder)
        self.process_btn.clicked.connect(self._emit_process)
        self.cancel_btn.clicked.connect(lambda: self.cancelRequested.emit())

        self.progress = QtWidgets.QProgressBar()
        self.progress.setMinimum(0)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)  # show % by default

        # NEW: shows the file currently being processed
        self.current_file_label = QtWidgets.QLabel("Ready.")
        self.current_file_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.folder_edit, 1)
        row.addWidget(self.browse_btn)
        row.addWidget(self.process_btn)
        row.addWidget(self.cancel_btn)

        main = QtWidgets.QVBoxLayout(self)
        main.addLayout(row)
        main.addWidget(self.progress)
        main.addWidget(self.current_file_label)   # <-- NEW
        main.addWidget(self.log, 1)

    def set_busy(self, running: bool):
        self.process_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        self.browse_btn.setEnabled(not running)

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

    # UPDATED: include current_path
    def update_progress(self, maximum: int, value: int, current_path: str = ""):
        self.progress.setMaximum(maximum)
        self.progress.setValue(value)

        # show "%p% (v/m)" + keep file name separate in the label
        self.progress.setFormat("%p%  (%v/%m)")

        print(f"Processing {value}/{maximum}: {current_path}")

        if current_path:
            base = os.path.basename(current_path)
            self.current_file_label.setText(f"Processing {value}/{maximum}: {base}")
            self.current_file_label.setToolTip(current_path)
        else:
            # starting state or reset
            if maximum == 0:
                self.current_file_label.setText("Ready.")
            else:
                self.current_file_label.setText(f"0/{maximum} files")

        QtWidgets.QApplication.processEvents()

    def log_message(self, text: str):
        self.log.appendPlainText(text)
        QtWidgets.QApplication.processEvents()

    def done(self, message: str = "Processing complete!"):
        QtWidgets.QMessageBox.information(self, "Done", message)
        self.current_file_label.setText("Ready.")


class IndexWorker(QtCore.QObject):
    started    = QtCore.pyqtSignal(int)                 # total
    progressed = QtCore.pyqtSignal(int, int, str)       # done, total, path
    logged     = QtCore.pyqtSignal(str)
    finished   = QtCore.pyqtSignal()
    cancelled  = QtCore.pyqtSignal()

    def __init__(self, folder_path: str):
        super().__init__()
        self.folder_path = folder_path
        self._cancelled = False

    @QtCore.pyqtSlot()
    def run(self):
        process_images(
            self.folder_path,
            on_start    = lambda total: self.started.emit(total),
            on_progress = lambda done, total, fp: self.progressed.emit(done, total, fp),
            on_log      = lambda msg: self.logged.emit(msg),
            on_done     = lambda: self.finished.emit(),
            on_cancel   = lambda: self.cancelled.emit(),
            should_cancel = lambda: self._cancelled
        )

    @QtCore.pyqtSlot()
    def request_cancel(self):
        self._cancelled = True


# -----------------------------
# Main window 
# -----------------------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI-Driven Image Search")
        
        self.text_tab  = SearchByTextTab()
        self.image_tab = SearchByImageTab()
        self.index_tab = IndexingTab()

        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self.text_tab,  "Search By Text")
        tabs.addTab(self.image_tab, "Search By Image")
        tabs.addTab(self.index_tab, "Embedding && Indexing")
        self.setCentralWidget(tabs)

        # Start indexing
        self.index_tab.processRequested.connect(self._start_indexing_worker)
        # Cancel request
        self.index_tab.cancelRequested.connect(self._cancel_indexing_worker)

    def _on_index_started(self, total: int):
        # no current file yet
        self.index_tab.update_progress(total, 0, "")

    def _on_index_progress(self, done: int, total: int, fp: str):   
        # pass the current file path so the label shows it
        print(f"Processing {done}/{total}: {fp}")
        self.index_tab.update_progress(total, done, fp)

    def _on_index_log(self, msg: str):
        self.index_tab.log_message(msg)

    def _start_indexing_worker(self, folder: str):
        self.index_tab.log.clear()
        self.index_tab.update_progress(0, 0)
        self.index_tab.set_busy(True)

        self._index_thread = QtCore.QThread(self)
        self._index_worker = IndexWorker(folder)
        self._index_worker.moveToThread(self._index_thread)

        # Wire signals
        self._index_thread.started.connect(self._index_worker.run)
        self._index_worker.started.connect(self._on_index_started)
        self._index_worker.progressed.connect(self._on_index_progress)
        self._index_worker.logged.connect(self.index_tab.log_message)

        # Finish OK
        self._index_worker.finished.connect(self._finish_indexing_ok)
        # Finish via cancel
        self._index_worker.cancelled.connect(self._finish_indexing_canceled)

        self._index_thread.start()

    def _cancel_indexing_worker(self):
        if hasattr(self, "_index_worker") and self._index_worker:
            # Grey out the cancel button immediately
            self.index_tab.cancel_btn.setEnabled(False)
            self.index_tab.log_message("Cancel requested…")
            self._index_worker.request_cancel()

    def _cleanup_indexing(self):
        # Common cleanup for both cases
        try:
            self._index_thread.quit()
            self._index_thread.wait()
        except Exception:
            pass
        if hasattr(self, "_index_worker") and self._index_worker:
            self._index_worker.deleteLater()
        if hasattr(self, "_index_thread") and self._index_thread:
            self._index_thread.deleteLater()
        self.index_tab.set_busy(False)

    def _finish_indexing_ok(self):
        self.index_tab.done("Processing complete!")
        self._cleanup_indexing()

    def _finish_indexing_canceled(self):
        self.index_tab.done("Processing canceled.")
        self._cleanup_indexing()



# -----------------------------
# main (run app)
# -----------------------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.showMaximized()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
