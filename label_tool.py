"""
图像标注工具 (PyQt6)
功能:
  - 加载图片目录, 支持AI预测辅助排序
  - 键盘快捷键快速标注
  - 自动将标注结果移动到分类目录

用法: python label_tool.py
"""
import os
import sys
import shutil
import time

import cv2
import numpy as np
import yaml
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QProgressBar, QMessageBox,
    QSizePolicy, QGroupBox
)
from PyQt6.QtGui import QPixmap, QImage, QKeyEvent, QFont
from PyQt6.QtCore import Qt, QThread, pyqtSignal

try:
    import onnxruntime as ort
except ImportError:
    ort = None


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_for_onnx(img_bgr, img_size):
    """预处理图片用于ONNX推理"""
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    img = np.transpose(img, (2, 0, 1))[np.newaxis]
    return img


class AnalysisThread(QThread):
    """后台推理线程"""
    progress = pyqtSignal(int, int)  # current, total
    finished = pyqtSignal(list)  # results: [(path, pred_idx, pred_name, confidence), ...]

    def __init__(self, image_paths, onnx_path, class_map, img_size):
        super().__init__()
        self.image_paths = image_paths
        self.onnx_path = onnx_path
        self.class_map = class_map
        self.idx_to_class = {v: k for k, v in class_map.items()}
        self.img_size = img_size

    def run(self):
        session = ort.InferenceSession(
            self.onnx_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        input_name = session.get_inputs()[0].name
        results = []

        for i, path in enumerate(self.image_paths):
            self.progress.emit(i + 1, len(self.image_paths))
            try:
                img = cv2.imread(path)
                if img is None:
                    results.append((path, -1, 'error', 0.0))
                    continue
                inp = preprocess_for_onnx(img, self.img_size)
                probs = session.run(None, {input_name: inp})[0][0]
                pred_idx = int(np.argmax(probs))
                conf = float(probs[pred_idx])
                pred_name = self.idx_to_class.get(pred_idx, str(pred_idx))
                results.append((path, pred_idx, pred_name, conf))
            except Exception:
                results.append((path, -1, 'error', 0.0))

        self.finished.emit(results)


# 每个类别按钮的颜色
BUTTON_COLORS = [
    '#e74c3c', '#2ecc71', '#3498db', '#f1c40f',
    '#9b59b6', '#e67e22', '#1abc9c', '#34495e',
    '#e84393', '#00cec9', '#fdcb6e', '#6c5ce7',
]


class LabelApp(QMainWindow):
    """图像标注主界面"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("图像分类标注工具")
        self.setMinimumSize(900, 700)

        self.image_paths = []
        self.current_idx = 0
        self.class_map = {}
        self.idx_to_class = {}
        self.output_dir = ""
        self.onnx_path = ""
        self.img_size = 224
        self.predictions = {}  # path -> (pred_idx, pred_name, conf)

        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # --- 顶部控制区 ---
        ctrl_group = QGroupBox("控制面板")
        ctrl_layout = QHBoxLayout(ctrl_group)

        self.btn_load_dir = QPushButton("📁 加载图片目录")
        self.btn_load_dir.clicked.connect(self._load_image_dir)
        ctrl_layout.addWidget(self.btn_load_dir)

        self.btn_load_model = QPushButton("🤖 加载ONNX模型")
        self.btn_load_model.clicked.connect(self._load_model)
        ctrl_layout.addWidget(self.btn_load_model)

        self.btn_predict = QPushButton("⚡ AI预测排序")
        self.btn_predict.setEnabled(False)
        self.btn_predict.clicked.connect(self._run_prediction)
        ctrl_layout.addWidget(self.btn_predict)

        self.btn_set_output = QPushButton("📂 设置输出目录")
        self.btn_set_output.clicked.connect(self._set_output_dir)
        ctrl_layout.addWidget(self.btn_set_output)

        main_layout.addWidget(ctrl_group)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        # --- 图片显示区 ---
        self.image_label = QLabel("请加载图片目录")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image_label.setStyleSheet("background-color: #2c3e50; color: white; font-size: 16px;")
        main_layout.addWidget(self.image_label, stretch=1)

        # --- 信息区 ---
        info_layout = QHBoxLayout()
        self.lbl_filename = QLabel("文件: -")
        self.lbl_filename.setFont(QFont("Consolas", 10))
        info_layout.addWidget(self.lbl_filename)

        self.lbl_prediction = QLabel("预测: -")
        self.lbl_prediction.setFont(QFont("Consolas", 10))
        info_layout.addWidget(self.lbl_prediction)

        self.lbl_progress = QLabel("进度: 0/0")
        self.lbl_progress.setFont(QFont("Consolas", 10))
        info_layout.addWidget(self.lbl_progress)

        main_layout.addLayout(info_layout)

        # --- 类别按钮区 ---
        self.class_btn_group = QGroupBox("类别 (按数字键快速标注, Space=接受AI预测, A/D=上/下一张, Del=删除)")
        self.class_btn_layout = QHBoxLayout(self.class_btn_group)
        main_layout.addWidget(self.class_btn_group)

        # 导航按钮
        nav_layout = QHBoxLayout()
        self.btn_prev = QPushButton("⬅ 上一张 (A)")
        self.btn_prev.clicked.connect(self._prev_image)
        nav_layout.addWidget(self.btn_prev)

        self.btn_skip = QPushButton("跳过 (D) ➡")
        self.btn_skip.clicked.connect(self._next_image)
        nav_layout.addWidget(self.btn_skip)

        self.btn_delete = QPushButton("🗑 删除 (Del)")
        self.btn_delete.setStyleSheet("background-color: #c0392b; color: white;")
        self.btn_delete.clicked.connect(self._delete_image)
        nav_layout.addWidget(self.btn_delete)

        main_layout.addLayout(nav_layout)

    def _load_image_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "选择图片目录")
        if not dir_path:
            return

        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        self.image_paths = []
        for root, _, files in os.walk(dir_path):
            for f in sorted(files):
                if os.path.splitext(f)[1].lower() in exts:
                    self.image_paths.append(os.path.join(root, f))

        if not self.image_paths:
            QMessageBox.warning(self, "警告", "未找到图片文件")
            return

        self.current_idx = 0
        self.predictions.clear()
        self._show_current()
        self.setWindowTitle(f"标注工具 - {dir_path} ({len(self.image_paths)}张)")

    def _load_model(self):
        if ort is None:
            QMessageBox.warning(self, "错误", "onnxruntime未安装")
            return

        path, _ = QFileDialog.getOpenFileName(self, "选择ONNX模型", "", "ONNX (*.onnx)")
        if not path:
            return
        self.onnx_path = path

        # 加载class_map
        meta_path = os.path.join(os.path.dirname(path), 'class_map.yaml')
        if os.path.exists(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = yaml.safe_load(f)
            self.class_map = meta.get('class_map', {})
            self.img_size = meta.get('img_size', 224)
        else:
            # 手动输入类别
            QMessageBox.information(self, "提示", "未找到class_map.yaml，请确保exports目录下有此文件")
            return

        self.idx_to_class = {v: k for k, v in self.class_map.items()}
        self._rebuild_class_buttons()
        self.btn_predict.setEnabled(len(self.image_paths) > 0)
        QMessageBox.information(self, "成功", f"模型已加载\n类别: {list(self.class_map.keys())}")

    def _rebuild_class_buttons(self):
        """根据class_map重建类别按钮"""
        # 清除旧按钮
        while self.class_btn_layout.count():
            item = self.class_btn_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for cls_name, cls_idx in sorted(self.class_map.items(), key=lambda x: x[1]):
            color = BUTTON_COLORS[cls_idx % len(BUTTON_COLORS)]
            btn = QPushButton(f"[{cls_idx + 1}] {cls_name}")
            btn.setStyleSheet(f"background-color: {color}; color: white; font-weight: bold; padding: 8px;")
            btn.clicked.connect(lambda checked, idx=cls_idx: self._assign_class(idx))
            self.class_btn_layout.addWidget(btn)

    def _set_output_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if dir_path:
            self.output_dir = dir_path
            QMessageBox.information(self, "设置", f"输出目录: {dir_path}")

    def _run_prediction(self):
        if not self.image_paths or not self.onnx_path:
            return

        self.progress_bar.setVisible(True)
        self.progress_bar.setMaximum(len(self.image_paths))
        self.btn_predict.setEnabled(False)

        self.analysis_thread = AnalysisThread(
            self.image_paths, self.onnx_path, self.class_map, self.img_size
        )
        self.analysis_thread.progress.connect(self._on_progress)
        self.analysis_thread.finished.connect(self._on_prediction_done)
        self.analysis_thread.start()

    def _on_progress(self, current, total):
        self.progress_bar.setValue(current)

    def _on_prediction_done(self, results):
        self.progress_bar.setVisible(False)
        self.btn_predict.setEnabled(True)

        # 保存预测结果
        for path, pred_idx, pred_name, conf in results:
            self.predictions[path] = (pred_idx, pred_name, conf)

        # 按类别、置信度排序
        self.image_paths.sort(key=lambda p: (
            self.predictions.get(p, (-1, '', 0))[0],
            -self.predictions.get(p, (-1, '', 0))[2]
        ))

        self.current_idx = 0
        self._show_current()
        QMessageBox.information(self, "完成", f"预测完成，已按类别和置信度排序")

    def _show_current(self):
        if not self.image_paths:
            self.image_label.setText("无图片")
            return
        if self.current_idx >= len(self.image_paths):
            self.image_label.setText("已全部标注完成!")
            return

        path = self.image_paths[self.current_idx]
        self.lbl_filename.setText(f"文件: {os.path.basename(path)}")
        self.lbl_progress.setText(f"进度: {self.current_idx + 1}/{len(self.image_paths)}")

        # 预测信息
        if path in self.predictions:
            pred_idx, pred_name, conf = self.predictions[path]
            color = '#2ecc71' if conf >= 0.7 else '#e67e22'
            self.lbl_prediction.setText(f"预测: {pred_name} ({conf:.2%})")
            self.lbl_prediction.setStyleSheet(f"color: {color}; font-weight: bold;")
        else:
            self.lbl_prediction.setText("预测: -")
            self.lbl_prediction.setStyleSheet("")

        # 显示图片
        img = cv2.imread(path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = img.shape
            # 缩放到显示区域
            label_w = self.image_label.width()
            label_h = self.image_label.height()
            scale = min(label_w / w, label_h / h, 1.0)
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h))

            qimg = QImage(img.data, new_w, new_h, new_w * ch, QImage.Format.Format_RGB888)
            self.image_label.setPixmap(QPixmap.fromImage(qimg))
        else:
            self.image_label.setText(f"无法读取: {os.path.basename(path)}")

    def _assign_class(self, class_idx):
        """将当前图片标注为指定类别"""
        if not self.image_paths or self.current_idx >= len(self.image_paths):
            return
        if not self.output_dir:
            QMessageBox.warning(self, "提示", "请先设置输出目录")
            return

        path = self.image_paths[self.current_idx]
        cls_name = self.idx_to_class.get(class_idx, str(class_idx))
        target_dir = os.path.join(self.output_dir, cls_name)
        os.makedirs(target_dir, exist_ok=True)

        fname = os.path.basename(path)
        target_path = os.path.join(target_dir, fname)
        if os.path.exists(target_path):
            name, ext = os.path.splitext(fname)
            target_path = os.path.join(target_dir, f"{name}_{int(time.time())}{ext}")

        shutil.move(path, target_path)
        self.image_paths.pop(self.current_idx)
        if self.current_idx >= len(self.image_paths):
            self.current_idx = max(0, len(self.image_paths) - 1)
        self._show_current()

    def _delete_image(self):
        """删除当前图片到_deleted目录"""
        if not self.image_paths or self.current_idx >= len(self.image_paths):
            return
        if not self.output_dir:
            QMessageBox.warning(self, "提示", "请先设置输出目录")
            return

        path = self.image_paths[self.current_idx]
        trash_dir = os.path.join(self.output_dir, '_deleted')
        os.makedirs(trash_dir, exist_ok=True)

        fname = os.path.basename(path)
        target = os.path.join(trash_dir, fname)
        if os.path.exists(target):
            name, ext = os.path.splitext(fname)
            target = os.path.join(trash_dir, f"{name}_{int(time.time())}{ext}")

        shutil.move(path, target)
        self.image_paths.pop(self.current_idx)
        if self.current_idx >= len(self.image_paths):
            self.current_idx = max(0, len(self.image_paths) - 1)
        self._show_current()

    def _next_image(self):
        if self.current_idx < len(self.image_paths) - 1:
            self.current_idx += 1
            self._show_current()

    def _prev_image(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            self._show_current()

    def _accept_prediction(self):
        """接受AI预测"""
        if not self.image_paths or self.current_idx >= len(self.image_paths):
            return
        path = self.image_paths[self.current_idx]
        if path in self.predictions:
            pred_idx = self.predictions[path][0]
            if pred_idx >= 0:
                self._assign_class(pred_idx)

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()
        if key == Qt.Key.Key_Space:
            self._accept_prediction()
        elif key == Qt.Key.Key_A:
            self._prev_image()
        elif key == Qt.Key.Key_D:
            self._next_image()
        elif key == Qt.Key.Key_Delete:
            self._delete_image()
        elif Qt.Key.Key_1 <= key <= Qt.Key.Key_9:
            idx = key - Qt.Key.Key_1  # Key_1 -> 0
            if idx in self.idx_to_class:
                self._assign_class(idx)
        else:
            super().keyPressEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = LabelApp()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
