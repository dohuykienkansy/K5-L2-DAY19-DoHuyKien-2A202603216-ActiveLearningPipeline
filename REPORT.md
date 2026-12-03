# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO gốc), giữ nguyên cấu hình suốt các vòng: `epochs=50, imgsz=640, batch=8, freeze=23, optimizer=AdamW, lr0=0.001, seed=19, deterministic=True`. Mỗi vòng train lại từ weight COCO trên toàn bộ nhãn đã gán (round1 = round0 + round1, round2 = round0 + round1 + round2).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test, tổng 106 box gồm `car` 87, `truck` 6, `pedestrian` 13 (theo số liệu in ra khi chạy `al.py import test`). Hai ảnh test không có vật nào đạt ngưỡng 16 px (`d19_139`, `d19_267`) vẫn được đánh dấu đã duyệt với 0 box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** dùng `al.py init --seed 42`. Cơ chế của công cụ: chia 258 ảnh pool theo 7 đoạn ghi (`R01, R02, R03, R07, R08, R09, R10`), xáo trộn theo seed rồi chọn xoay vòng giữa các đoạn ghi sao cho hai ảnh cùng đoạn cách nhau ít nhất 3 giây, nhằm phủ đều các bối cảnh thay vì dồn vào một đoạn. Tôi không thay ảnh thủ công nào trong `selections/round0.txt`.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): ngoài 22 tình huống trong `docs/GUIDELINE.md`, tôi chốt thêm một quy ước: khối thùng phẳng/trailer chở hàng nhìn thấy giữa đường nhưng không thấy đầu kéo thì bỏ như rơ-moóc đứng riêng (ví dụ khối tối giữa đường ở `d19_230` của vòng 2). Các trường hợp khác áp dụng đúng hướng dẫn: pickup thùng thấp kể cả có giá thang là `car` (`d19_037`, `d19_220` của test), pickup thùng hộp công cụ là `truck` (`d19_070`, `d19_272` của test), người đứng cạnh xe tuần tra không đạp xe là `pedestrian` (`d19_153` của vòng 2), xe buýt/shuttle bỏ hẳn (`d19_084` của test, `d19_093` của vòng 1).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.412 | 0.531 | 0.491 | 0.510 | 0.479 | 0.286 | 0.470 |
| round0 | 20 | 0.495 | 0.600 | 0.481 | 0.534 | 0.532 | 0.662 | 0.292 |
| round1 | 35 | 0.549 | 0.679 | 0.538 | 0.600 | 0.631 | 0.778 | 0.238 |
| round2 | 50 | 0.507 | 0.686 | 0.557 | 0.615 | 0.601 | 0.708 | 0.211 |

`Precision`, `Recall`, `F1` tính ở ngưỡng tin cậy 0,25 và cải thiện liên tục qua các vòng (F1: 0.510 → 0.534 → 0.600 → 0.615). `mAP50` tăng từ baseline lên round1 rồi giảm nhẹ ở round2 vì AP50 tính cả các dự đoán yếu từ 0,001 nên nhạy với thứ tự xếp hạng của các box; chi tiết ở mục 4.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 42 / 7 / 1 / 11 / 6 | `d19_008` (0.926), `d19_232` (0.912), `d19_143` (0.904), `d19_091` (0.893), `d19_093` (0.862): ngã tư xếp hàng 7-8 xe chồng lấp, hàng xe đậu trong bóng râm, cảnh có xe tải thùng to khiến model lẫn giữa `car`/`truck`; tôi xóa 1 box trùng (`d19_066`), xóa 1 box nhận nhầm xe buýt thành `truck` (`d19_093`), đổi pickup tối mép trái từ `truck` sang `car` (`d19_093`), thêm 11 box model bỏ sót (xe giữa ngã tư, người đứng góc, xe đỏ trong bóng). |
| round2 | 15 / 15 | 32 / 0 / 0 / 3 / 2 | `d19_207` (0.821), `d19_190` (0.758), `d19_153` (0.740), `d19_230` (0.704), `d19_048` và `d19_061` (0.500, 0 box): model phân vân trên xe đậu trong bóng râm, khối thùng tối giữa đường và hai ảnh mà model không dự đoán box nào (bỏ sót hoàn toàn). Tôi xóa 1 box nhận nhầm khối bóng cây thành xe (`d19_207`), xóa 1 khối thùng phẳng không thấy đầu kéo (`d19_230`), thêm 3 xe đậu bị sót (`d19_089`, `d19_207`, `d19_271`). |

Không có ảnh nào trong hai vòng bị bỏ duyệt (duyệt đủ 15/15 cả hai vòng). Câu chuyện chính của vòng 1 là sửa lỗi lớp `car`/`truck` và bỏ box xe buýt; vòng 2 nhãn model sạch hơn hẳn nên chỉ cần xóa 2 box sai và bổ sung 3 xe bị sót.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) baseline COCO chưa biết chuẩn nhãn của lab: `mAP50` 0.412. Sau khi train trên 20 ảnh tự gán (round0), `mAP50` lên 0.495; sau round1 (35 ảnh) đạt đỉnh 0.549; round2 (50 ảnh) giảm còn 0.507. Theo từng lớp: `car` 0.479 → 0.532 → 0.631 → 0.601; `truck` 0.286 → 0.662 → 0.778 → 0.708; `pedestrian` 0.470 → 0.292 → 0.238 → 0.211. Ở ngưỡng tin cậy 0,25, `Precision` 0.531 → 0.686 và `Recall` 0.491 → 0.557 tăng liên tục, `F1` 0.510 → 0.534 → 0.600 → 0.615. Như vậy model sau train "chắc tay" hơn nhiều (ít dự đoán sai hơn, bắt đúng nhiều hơn) nhưng thứ tự xếp hạng các box yếu (thành phần của AP50) ở round2 xấu đi, kéo `mAP50` giảm dù F1 tăng.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Cải thiện mạnh nhất là `truck`: 0.286 → 0.708 (+0.42). COCO định nghĩa `truck` rộng hơn chuẩn lab (thường gán cả xe buýt và xe bán tải/pickup thùng thấp vào `truck`, khiến baseline tạo tới 12 FP và precision chỉ đạt 0.200); sau khi train trên các vòng gán đúng chuẩn, số FP giảm dần `12 → 4 → 1 → 0` và AP50 tăng vọt. Kém nhất là `pedestrian`: giảm liên tục 0.470 → 0.211 vì (1) COCO `person` gồm cả người đạp xe, người trong xe còn lab quy ước tách chặt hơn, định nghĩa lệch nhau ngay từ baseline; (2) 13 box `pedestrian` trong test đều là người ở xa cao `23–37 px`, phần lớn là silhouette tối nơi bóng râm nên khi giữ nguyên `freeze=23` (chỉ train đầu phát hiện) model khó bắt các dáng người nhỏ; (3) trong 50 ảnh train chỉ có 8 ảnh chứa `pedestrian` (tổng 10 box), mẫu quá ít; (4) `gt` nhỏ (13) nên chỉ cần trượt hoặc lệch xếp hạng 1–2 box là AP50 tụt mạnh.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - Bỏ sót (FN) của round2: `d19_042.jpg`, GT box `car` (264, 143, 285, 162) — chiếc van trắng ở xa giữa ngã tư bị bỏ sót hoàn toàn (không có dự đoán nào ở đó). Giả thuyết: vật nhỏ (~19 px), nằm trong vùng ngược sáng nhẹ giữa ảnh, chi tiết mờ ở `imgsz=640` nên model không còn box nào kể cả ở conf thấp. Tương tự cả 3 `truck` bị bỏ sót ở round2 (hai đầu kéo `d19_024`, `d19_168` và xe tải xa `d19_042`) đều là xe ở xa hoặc bị che khuất một phần, trong khi tập train chỉ có 11 box `truck` (và vòng 2 không có thêm mẫu `truck` nào).
  - Nhận nhầm (FP) của round2: `d19_170.jpg`, dự đoán `car` conf 0.925 box (184, 149, 220, 174) so với GT (172, 153, 212, 177) — model tìm đúng chiếc sedan trắng giữa ảnh nhưng hộp lệch phải khoảng 12 px, IoU chỉ 0.47 nên bị tính FP. Giả thuyết: một trong hai hộp chưa sát thân xe — khả năng cao GT của tôi lệch trái một ít hoặc model bám vào phần thân sau sáng hơn của xe. Một FP khác: `d19_214.jpg` dự đoán `pedestrian` conf 0.27 box (155, 149, 167, 167) ở vùng đường xa — khả năng là khối bóng/bụi nhỏ bị nhận nhầm thành người; với `car` FP = 25 thì phần lớn là các hộp lệch 5-10 px khỏi GT trên những xe đậu dày (d19_170, d19_280, d19_174).
  - Điểm đáng chú ý khác: `truck` ở round2 có FP = 0 (trước đó round1 nhầm pickup trắng `d19_037` thành `truck`), nghĩa là sau khi thấy thêm dữ liệu model hết nhận nhầm lớp này nhưng lại hụt mất 1 TP trên đầu kéo `d19_024` (từng bắt được ở round1 với conf 0.319), khiến tổng FN tăng `2 → 3` và AP50 `truck` giảm `0.778 → 0.708`.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 tôi chọn trải đều 7 đoạn ghi theo chiến lược đa dạng (mỗi đoạn ghi đều có mặt, cách nhau ≥ 3 giây), nên thấy đủ bối cảnh nhưng mỗi cảnh chỉ lấy 2-3 ảnh. Từ vòng 1, model chọn theo điểm bất định nên dồn vào các cảnh khó: ngã tư xếp hàng nhiều xe chồng lấp (`d19_008`, điểm 0.93), hàng xe đậu trong bóng râm (`d19_143`, `d19_089`), cảnh có xe tải thùng to gây lẫn `car`/`truck` (`d19_232`, `d19_093`), và cả hai ảnh model không dự đoán box nào (`d19_048`, `d19_061`, điểm 0.5) để bắt lỗi bỏ sót hoàn toàn. Nói cách khác, vòng 0 mua "độ phủ", các vòng sau mua "độ khó" — đúng ý đồ của uncertainty sampling, và chính các ảnh khó này đem lại mức tăng Precision/Recall rõ nhất ở round1.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Mẫu test rất nhỏ và chỉ từ `R04, R05, R06` nên các frame trong cùng một đoạn khá giống nhau (cùng ánh sáng, cùng khúc đường), khó đo khả năng tổng quát thật. Quan trọng hơn, số GT mỗi lớp chênh lệch lớn (`car` 87 so với `truck` 6, `pedestrian` 13): chỉ cần trượt hoặc đổi thứ tự xếp hạng 1–2 box ở lớp hiếm là AP50 lớp đó nhảy vài phần trăm. Hiệu ứng này nhìn thấy rõ trong chính số liệu của tôi: ở lớp `pedestrian` (`gt = 13`), giữa `round0` và `round1` số TP ở ngưỡng `0.25` tăng `1 → 2` (`FN` `12 → 11`, `FP` giữ `3`) nhưng `AP50` vẫn tụt `0.054` (`0.292 → 0.238`) do thứ tự xếp hạng các dự đoán dưới ngưỡng `0.25` thay đổi, rồi sang `round2` giữ `TP = 2` (`FP` `3 → 2`) mà `AP50` tiếp tục giảm `0.027`; tương tự ở lớp `truck` (`gt = 6`), giữa `round1` và `round2` model loại được `1 FP` (`1 → 0`) nhưng hụt `1 TP` trên `d19_024` (`4 → 3`, `FN` tăng `2 → 3`) khiến `AP50` giảm `0.070` (`0.778 → 0.708`). Vì vậy chênh lệch nhỏ giữa các vòng nên đọc như "dao động do mẫu nhỏ" chứ không phải xu hướng chắc chắn.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round2 vì đã đủ hai vòng active learning theo yêu cầu đề bài và ngân sách thời gian 240 phút cần dành cho soát nhãn và báo cáo; `selections/round3.txt` và `prelabels/round3.xml` do round2 sinh ra được giữ nguyên trong repo. Nếu có thêm hai giờ tôi sẽ: (1) gán và chạy round3 với 15 ảnh đã được chọn sẵn; (2) rà soát lại độ nhất quán nhãn `pedestrian` trên tập train (đặc biệt các trường hợp người đứng xa/bóng râm ở ngưỡng 16 px) để tránh tín hiệu mâu thuẫn khi cập nhật đầu phát hiện; (3) thử một thí nghiệm tách riêng bỏ `freeze=23` để fine-tune sâu hơn trên 50 ảnh train hiện có, kiểm chứng xem mAP50 giảm ở round2 có phải do đầu phân loại chưa đủ dữ liệu hay không; (4) cân bằng thêm dữ liệu cho `truck` và `pedestrian` (bổ sung ảnh pool có người đi bộ và xe tải) thay vì chọn hoàn toàn theo uncertainty.
