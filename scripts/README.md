# Scripts

Thuộc Phase 0, Phase 4, Phase 6, Phase 7 và Phase 10.

Thư mục này lưu các script chạy độc lập cho kiểm tra dữ liệu, tạo metadata,
chạy thí nghiệm và xuất báo cáo.

Đã có cho Phase 1:

- `check_image_quality.py`: đo resolution, tỷ lệ khung, brightness, contrast và
  sharpness; chỉ ghi báo cáo, không thay đổi ảnh.
- `preview_batch.py`: lưu một batch sau transform để kiểm tra trực quan.

```bash
python3 scripts/check_image_quality.py
python3 scripts/preview_batch.py
```

Việc còn lại:

- Tạo script smoke test ở Phase 4 nếu không chạy trực tiếp qua `src/train.py`.
- Tạo script launch E1, E2, E3 cho Phase 6.
- Tạo script gom kết quả và xuất bảng cho khóa luận ở Phase 7/10.
