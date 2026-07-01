# Tests

Thuộc Phase 0 đến Phase 7.

Thư mục này lưu test nhỏ để tránh sai mapping, sai shape tensor, sai loss hoặc sai metric.

Đã có:

- `test_dataset.py`: kiểm tra số mẫu, mapping nhãn, tensor
  `[B, 3, 224, 224]`, transform eval xác định, class weight, sampler,
  DataLoader và quality flag.

Chạy bằng:

```bash
python3 -m unittest discover -s tests -v
```

Việc còn lại:

- Test model forward ra đúng shape ở Phase 2.
- Test loss chạy được với batch giả ở Phase 3.
- Test metric/evaluation với dữ liệu giả nhỏ ở Phase 7.
