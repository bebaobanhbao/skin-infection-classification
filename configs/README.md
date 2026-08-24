# Configs

Thuộc Phase 1, Phase 3, Phase 4, Phase 6 và Phase 7.

Thư mục này lưu file cấu hình cho từng lần train, smoke test, đánh giá và thí nghiệm.

Đã có:

- `data.yaml`: transform, DataLoader, sampler và ngưỡng gắn cờ chất lượng ảnh
  cho Phase 1.

Việc còn lại:

- Tạo config cho smoke test ở Phase 4.
- Tạo config E1, E2, E3 cho Phase 6.
- Ghi rõ seed, batch size, learning rate, loss, sampler, checkpoint path và output path.
- Đảm bảo mỗi thí nghiệm có thể chạy lại chỉ từ một file config.
