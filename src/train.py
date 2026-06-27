"""Entrypoint huấn luyện và vòng lặp train/validation.

Thuộc Phase 3 và Phase 4.

TODO:
- Đọc config thí nghiệm.
- Tạo DataLoader, model, loss, optimizer và scheduler.
- Train theo epoch và đánh giá trên validation sau mỗi epoch.
- Theo dõi macro-F1 nhánh bệnh để lưu checkpoint tốt nhất.
- Thêm early stopping theo validation macro-F1.
- Ghi log loss/accuracy/macro-F1 vào `experiments/<run_name>/`.
- Hỗ trợ smoke test nhỏ trước khi train đầy đủ.
"""
