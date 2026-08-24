# Scripts

Thuộc Phase 0, Phase 4, Phase 6, Phase 7 và Phase 10.

Thư mục này lưu các script chạy độc lập cho kiểm tra dữ liệu, tạo metadata,
chạy thí nghiệm và xuất báo cáo.

Đã có cho Phase 1:

- `check_image_quality.py`: đo resolution, tỷ lệ khung, brightness, contrast và
  sharpness; chỉ ghi báo cáo, không thay đổi ảnh.
- `export_image_quality_csv.py`: xuất một dòng metric và cờ chất lượng cho từng
  ảnh trong dataset.
- `copy_low_quality_images.py`: dùng `shutil.copy2` để sao chép các ảnh có
  `quality_status=review` sang `outputs/anhkemchatluong/`, giữ nguyên cấu trúc
  split/lớp.
- `check_low_quality_image_sizes.py`: kiểm tra kích thước gốc của các ảnh đã
  copy và xuất `data/metadata/anhkemchatluong_image_sizes.csv`.
- `resize.py`: tạo dataset mới tại `outputs/resize`; loại khỏi output ảnh có cạnh
  ngắn dưới 128 px, resize ảnh vuông và letterbox-padding ảnh chữ nhật về
  224x224.
- `preview_batch.py`: lưu một batch sau transform để kiểm tra trực quan.

```bash
python3 scripts/check_image_quality.py
python3 scripts/export_image_quality_csv.py
python3 scripts/copy_low_quality_images.py
python3 scripts/check_low_quality_image_sizes.py
python3 scripts/resize.py
python3 scripts/preview_batch.py
```

Việc còn lại:

- Tạo script smoke test ở Phase 4 nếu không chạy trực tiếp qua `src/train.py`.
- Tạo script launch E1, E2, E3 cho Phase 6.
- Tạo script gom kết quả và xuất bảng cho khóa luận ở Phase 7/10.
