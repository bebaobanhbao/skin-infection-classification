# Metadata

Thuộc Phase 0.

Thư mục này lưu mapping nhãn, thống kê dataset và báo cáo chất lượng ảnh.

- `label_mapping.json`: nguồn nhãn cố định được Dataset Phase 1 đọc trực tiếp.
- `dataset_summary.json`: số ảnh và kết quả kiểm tra Phase 0.
- `image_quality_report.json`: các chỉ số và ứng viên nên xem lại thủ công.
- `image_quality_per_image.csv`: chỉ số, cờ lỗi và trạng thái `pass/review` của
  từng ảnh.
- `resize_manifest.csv`: ánh xạ ảnh nguồn sang `outputs/resize`, kích thước trước
  xử lý, vùng nội dung, padding và 33 ảnh bị loại khỏi output vì cạnh ngắn dưới
  128 px.

`image_quality_report.json` là báo cáo heuristic, không phải danh sách xóa.
