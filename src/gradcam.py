"""Sinh Grad-CAM để giải thích dự đoán của mô hình.

Thuộc Phase 8.

TODO:
- Load checkpoint đã train tốt nhất.
- Dùng target layer là block convolution cuối của ResNet-50.
- Sinh heatmap cho các ca đúng và ca sai.
- Lưu ảnh overlay Grad-CAM vào `outputs/gradcam/`.
- Kiểm tra mô hình tập trung vào tổn thương hay bị lệch sang nền/watermark/khung ảnh.
"""
