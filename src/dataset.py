"""Dataset, transform, sampler và DataLoader.

Thuộc Phase 1.

TODO:
- Đọc ảnh từ `data/images/{train,val,test}/<disease_class>/`.
- Ép ảnh về RGB và resize/crop về 224x224.
- Trả về tensor ảnh, nhãn bệnh và tùy chọn nhãn nhóm tác nhân.
- Tạo transform riêng cho train và val/test, dùng normalize ImageNet.
- Tính class weight theo tập train.
- Tạo WeightedRandomSampler khi bật trong config.
"""
