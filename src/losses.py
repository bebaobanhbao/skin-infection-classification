"""Hàm mất mát cho huấn luyện single-task và multi-task.

Thuộc Phase 3.

TODO:
- Tạo CrossEntropyLoss thường.
- Tạo Weighted CrossEntropyLoss với class weight từ tập train.
- Tạo FocalLoss cho dữ liệu mất cân bằng.
- Tạo loss đa nhiệm: `alpha * loss_agent + beta * loss_disease`.
- Cho phép chọn loại loss và trọng số loss từ config.
"""
