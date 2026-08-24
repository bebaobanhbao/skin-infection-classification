# Phân loại bệnh da nhiễm trùng

Pipeline phân loại bệnh da nhiễm trùng dùng ResNet-50 khởi tạo ImageNet và mô
hình đa nhiệm.

Các phase chính:

1. Phase 0: xác nhận môi trường, dữ liệu, mapping nhãn.
2. Phase 1: data pipeline, transform, sampler.
3. Phase 2: mô hình single-task và multi-task.
4. Phase 3: loss, train loop, checkpoint, log.
5. Phase 4: smoke test end-to-end.
6. Phase 5: t-SNE/UMAP để quyết định metric learning.
7. Phase 6: chạy ma trận thí nghiệm.
8. Phase 7: đánh giá, thống kê, confusion matrix.
9. Phase 8: Grad-CAM.
10. Phase 9: demo app nếu cần.
11. Phase 10: tái lập kết quả và viết khóa luận.

## Phase 1 — Data pipeline

Pipeline hiện hỗ trợ:

- Nguồn dữ liệu Phase 1 tại `outputs/resize`, gồm ảnh RGB 224x224.
- Dataset 12 bệnh với nhãn kép bệnh/tác nhân.
- Train augmentation bảo thủ và val/test transform xác định.
- ImageNet normalization.
- Class weight, `WeightedRandomSampler` và DataLoader có seed.
- Audit chất lượng ảnh không phá dữ liệu.

Chạy test và công cụ kiểm tra:

```bash
python3 -m unittest discover -s tests -v
python3 scripts/check_image_quality.py
python3 scripts/export_image_quality_csv.py
python3 scripts/preview_batch.py
```

Cấu hình và đường dẫn dataset nằm tại `configs/data.yaml`. Báo cáo chất lượng chỉ gắn cờ ứng viên
xem thủ công; không được dùng để tự động xóa ảnh.
