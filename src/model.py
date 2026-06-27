"""Định nghĩa mô hình single-task và multi-task.

Thuộc Phase 2.

TODO:
- Tạo backbone ResNet-50 khởi tạo ImageNet.
- Bỏ fully-connected layer gốc để lấy embedding 2048 chiều.
- Tạo head single-task cho phân loại bệnh.
- Tạo head multi-task gồm nhánh nhóm tác nhân và nhánh bệnh.
- Trả thêm embedding để dùng cho t-SNE, UMAP và Grad-CAM.
"""
