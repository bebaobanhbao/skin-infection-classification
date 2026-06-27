# Phân loại bệnh da nhiễm trùng

Project scaffold cho pipeline phân loại bệnh da nhiễm trùng dùng ResNet-50 khởi tạo ImageNet và mô hình đa nhiệm.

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

TODO:
- Copy ảnh vào `data/images/{train,val,test}/<disease_class>/`.
- Đặt CSV split, manifest, summary vào `data/splits/`.
- Đặt mapping nhãn và thống kê phụ vào `data/metadata/`.
- Implement lần lượt các module trong `src/` theo phase tương ứng.
