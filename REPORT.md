# Báo cáo Day 18

Mã số: 2A202604047

Link fork GitHub: https://github.com/PHai237/K5-L2-DAY18-PhamHai-2A202604047-DomainGapAugmentation

Nơi train và thiết bị (CPU/GPU): Google Colab, GPU Tesla T4 15 GB; YOLO26n, seed 0 cho cả 9 lượt.

## 1. Dữ liệu và rà nhãn

Em đã rà bằng tay 24 ảnh test và 30 ảnh train, tổng cộng 54 ảnh. Em giữ nguyên nguồn, giấy phép, ảnh và nhãn simulator. Bộ nhãn thật đã rà được dùng theo đúng vai trò từng tập. Kết quả đối chiếu sau bộ lọc của lệnh `labels` như sau:

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 103 | 24 | 103 | 23 | 1 | 17 |
| real_train (30 ảnh) | 137 | 14 | 130 | 10 | 11 | 37 |
| Tổng (54 ảnh) | 240 | 38 | 233 | 33 | 12 | 54 |

Tổng số box dùng sau xử lý là 278, gồm 233 box giữ nguyên, 33 box chỉnh và 12 box thêm. Có 99 thao tác chỉnh, thêm và xóa theo cách ghép box của script. Script tính giữ nguyên khi cùng lớp và từng tọa độ lệch không quá 1 pixel; các box còn lại được ghép theo IoU ít nhất 0,5 để tính chỉnh. Đây là số đối chiếu tự động, không phải nhật ký từng thao tác chuột.

Hai XML đã rà có 283 box: test có 128 và train có 155. Hàm `read_xml` trong `scripts/lab.py` chỉ giữ box có diện tích ít nhất `MIN_AREA = 144` pixel vuông. Năm box car bị lọc gồm `r034.jpg` (20×6 = 120), `r055.jpg` (11×10 = 110), hai box ở `r057.jpg` (15×8 = 120 và 14×9 = 126), và `r060.jpg` (12×11 = 132). Vì vậy test còn 127 box, train còn 151 box, tổng 278. Bộ lọc dùng diện tích, không bắt buộc cả hai chiều đều từ 12 pixel. XML vẫn giữ nguyên năm box này.

Đối chiếu trước và sau cho thấy `r012.jpg` có box car đổi từ (38,141,71,154) thành (38,141,63,154). Ở `r024.jpg`, hai box person được mở rộng lên phía đầu: tọa độ y trên từ 130 xuống 109 và từ 126 xuống 102. Đây là hai ảnh thực sự thay đổi nhãn. Ảnh soát nằm ở [test_labels.jpg](results/test_labels.jpg) và [train_labels.jpg](results/train_labels.jpg).

Trường hợp khó em đã gặp là người có phần đầu bị làm mờ để bảo mật danh tính. Em vẫn box cả phần đầu khi nhận ra đó là người đi bộ, vì làm mờ không đồng nghĩa với bị che khuất; box vẫn sát phần nhìn thấy theo hướng dẫn. Các lỗi cần rà gồm box thiếu phần người, vật nhỏ bị bỏ sót và box gán thừa.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 63.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 50.9 | 64.0 | 37.7 | 87.8 |
| synth_only | 32.1 | 38.4 | 25.9 | 95.5 |

Em tính domain gap của `synth_only` bằng 95.5 − 32.1 = 63.4 điểm AP50. Model chỉ train synthetic đạt điểm cao trên ảnh mô phỏng nhưng thấp hơn rõ trên ảnh thật; AP50 thật thấp hơn `real_only` 18.8 điểm. Hai baseline đều dùng 400 bước mục tiêu, imgsz 480, freeze 10 và seed 0.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), ô `r028.jpg` có nhiều box đỏ ở các xe xa và cả chiếc xe lớn sát camera bên phải. Khung đỏ trên chiếc xe lớn cho thấy model bỏ sót xe này theo tiêu chí đánh giá, nên lỗi không chỉ xảy ra với vật nhỏ. Trong các ảnh batch đã xem, ảnh synthetic có người giữa đường, xe buýt và bối cảnh đêm, mưa hoặc sương; ảnh thật có nhiều xe xa, người trên vỉa hè, bóng cây và vùng sáng tối mạnh. Đây là quan sát từ ảnh minh họa, chưa phải thống kê toàn bộ dữ liệu. Các khác biệt này có thể góp phần gây gap nhưng chưa được kiểm chứng riêng từng yếu tố.

## 3. Quá trình thử nghiệm

Em thử hai lượng synthetic là 100 và 200 ảnh, lấy từ 448 ảnh có sẵn bằng cơ chế chọn của script với seed 0. Cấu hình không dùng bộ lọc ngày/đêm, mưa, sương, số vật thể hoặc danh sách loại ảnh. Vì vậy đây là thử số lượng và tỷ lệ trộn, chưa phải chọn lọc thủ công theo bối cảnh. Mọi lượt đều giữ 400 bước mục tiêu, freeze 10 và seed 0; chỉ `thu7` dùng imgsz 640, các lượt trước dùng 480.

| Lượt | Giả thuyết và thay đổi | Kết quả trên ảnh thật | Quyết định tiếp theo |
|---|---|---|---|
| thu1 | Thêm 200 synthetic vào 30 ảnh thật để tăng dữ liệu train. | AP50 57.9, tăng 7.0 điểm so với real_only. | Giảm xuống 100 synthetic để kiểm tra tỷ lệ trộn. |
| thu2 | Giảm synthetic 200 → 100, giữ các phần khác của thu1. | AP50 57.2, giảm 0.7; Recall 56.7, tăng 1.6 điểm. | Chênh lệch nhỏ, chưa kết luận 200 ảnh tốt hơn; thử lật ngang. |
| thu3 | Thêm fliplr=0.5 vào thu2 để tăng đa dạng vị trí vật thể. | AP50 55.8, giảm 1.4 điểm. | Lật ngang riêng chưa giúp ở lượt này; thử thêm Copy-Paste person. |
| thu4 | Giữ thu3, thêm copies=1, apply_to=real, paste_person=3 để tăng người trên nền thật. | AP50 59.8, tăng 4.0; person 44.4 → 49.2; Recall 55.1 → 63.8. | Thử Copy-Paste với 200 synthetic và bỏ lật ngang. |
| thu5 | Tăng synthetic lên 200 và bỏ fliplr, giữ Copy-Paste person. | AP50 54.4, giảm 5.4 so với thu4. | Không giữ tổ hợp này; quay lại thu4 để tăng tần suất ảnh thật. |
| thu6 | Từ thu4, tăng real=1 → 3 để tăng tần suất ảnh thật. | AP50 60.4, tăng 0.6 so với thu4. | Giữ cấu hình để thử độ phân giải cao hơn. |
| thu7 | Giữ thu6, chỉ tăng imgsz 480 → 640 để kiểm tra khả năng phát hiện vật nhỏ. | AP50 67.6, tăng 7.2 so với thu6. | Chọn thu7 theo AP50 trên 24 ảnh thật. |

Ở `thu5`, em đổi đồng thời hai yếu tố nên không thể kết luận riêng lượng synthetic hay việc bỏ lật ngang gây giảm điểm. `thu6` được so với `thu4` vì đây là cấu hình gốc được quay lại. Số 90 lượt ảnh thật ở `thu6` và `thu7` là 30 ảnh gốc lặp ba lần, không phải 90 ảnh độc lập. Copy-Paste tạo 30 ảnh bổ sung từ 30 ảnh thật gốc, không nhân thành 90 bản bổ sung theo hệ số lặp.

[thu2_batch.jpg](results/thu2_batch.jpg) có cả ảnh thật và synthetic. So ô `r046.jpg` với [thu3_batch.jpg](results/thu3_batch.jpg), ảnh và box được lật ngang tương ứng; các xe vẫn nhận ra và box đi cùng vật thể. [thu4_augmented.jpg](results/thu4_augmented.jpg) có ảnh gốc bên trái, bản biến đổi bên phải: hàng đầu xuất hiện người mô phỏng được dán lên nền thật, còn hàng thứ hai không thấy người được thêm. Trong `scripts/augment.py`, số người được chọn ngẫu nhiên từ 0 đến 3, và vị trí có thể bị loại do kích thước hoặc mức che box cũ vượt 30%. Vì vậy `paste_person=3` không có nghĩa ảnh nào cũng có đúng ba người mới.

Trong [thu7_batch.jpg](results/thu7_batch.jpg), ô `r064_c1.jpg` có người được dán kèm box person; các box xe vẫn nằm trên xe. Tuy nhiên, kiểm một số ô minh họa chưa chứng minh mọi ảnh biến đổi đều hợp lý. Em không sửa `scripts/augment.py` hoặc `scripts/lab.py`.

## 4. Kết quả và kết luận

Bảng dưới lấy từ `python scripts/lab.py compare`. Các số đo đã được tính lại từ dự đoán trên cả `test_real` và `test_synth`, đối chiếu với JSON của đủ hai baseline và bảy thử nghiệm.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 50.9 | 64.0 | 37.7 | 55.1 | 71.4 | 87.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.1 | 38.4 | 25.9 | 26.0 | 78.6 | 95.5 |
| thu7 | 90+100+30 | 400 | 640 | 10 | 67.6 | 72.1 | 63.1 | 64.6 | 75.2 | 99.8 |
| thu6 | 90+100+30 | 400 | 480 | 10 | 60.4 | 68.6 | 52.3 | 60.6 | 72.0 | 100.0 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 59.8 | 70.4 | 49.2 | 63.8 | 73.0 | 97.7 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 57.9 | 69.6 | 46.3 | 55.1 | 82.4 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 57.2 | 69.7 | 44.7 | 56.7 | 79.1 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 55.8 | 67.1 | 44.4 | 55.1 | 82.4 | 99.8 |
| thu5 | 30+200+30 | 400 | 480 | 10 | 54.4 | 68.9 | 39.8 | 61.4 | 74.3 | 100.0 |

Em chọn cấu hình `thu7` trong [experiments/thu7.json](experiments/thu7.json) vì đạt AP50 cao nhất trên 24 ảnh thật dùng để so cấu hình. Cấu hình cuối cùng là:

```json
{
  "note": "Tang do phan giai dau vao len 640 de kiem tra kha nang phat hien vat the nho.",
  "real": 3,
  "synth": {"count": 100},
  "augment": {"fliplr": 0.5},
  "offline": {"copies": 1, "apply_to": "real", "paste_person": 3},
  "iterations": 400,
  "imgsz": 640,
  "freeze": 10
}
```

So với `real_only`, AP50 thật tăng 67.6 − 50.9 = 16.7 điểm; AP50 car tăng 8.1 điểm, AP50 person tăng 25.4 điểm, Recall tăng 9.5 điểm và Precision tăng 3.8 điểm. Trong [thu7_misses.jpg](results/thu7_misses.jpg), xe lớn bên phải ở `r028.jpg` đã có khung xanh, nhưng vẫn còn box đỏ ở nhiều vật xa và ở hai người trong `r024.jpg`. Kết quả tốt hơn baseline nhưng vẫn còn bỏ sót.

Giới hạn chính là chỉ có 24 ảnh thật để so và chọn cấu hình. Em đã thử nhiều cấu hình trên cùng tập này nên có nguy cơ tối ưu quá mức, chưa thể coi mức tăng là khả năng tổng quát hóa trên ảnh mới. Mọi lượt dùng seed 0 nên chưa đánh giá độ ổn định qua nhiều seed. Tăng imgsz lên 640 không tạo thêm chi tiết thật vì cả 54 ảnh nguồn đều có kích thước 480×300. Mức tăng của thu7 cũng chưa chứng minh riêng chất lượng phát hiện vật nhỏ đã tăng nếu chưa phân tích theo kích thước box.

Mức cải thiện 16.7 điểm chỉ được đo trên tập so cấu hình. Em chưa có kết quả trên tập chấm riêng của Coach nên không khẳng định đã đạt 5 điểm cải thiện cuối rubric.
