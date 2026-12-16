# Roadmap triển khai trạng thái thế giới cho World2

- **Status** Đề xuất triển khai, bản 1.0. Các mã W0-W6 và R là gói nghiên cứu nội bộ trong tài liệu này. Các bước S1-S8 (gồm S6b), tiêu chí M0-M6 và quyền quyết định phát hành vẫn theo hồ sơ hiện có.
- **Last updated** 2026-12-16 (ADR-054 chấp thuận ADR-053, §11)
- **Related** [Nghiên cứu và phép phát lại](08-decision-sufficient-world-state.md), [PRD](05-prd.md), [kế hoạch đo](03-eval-plan.md), [rủi ro](04-roadmap-and-risks.md), [quyết định kiến trúc](../memory/DECISIONS.md).

## 1. Quyết định đầu tư và thứ tự triển khai

**Đề xuất dành 10 ngày công đầu tiên [estimate] cho một lát cắt chạy trên CPU.** Kết quả cần đọc được là vì sao cùng một mục tiêu có thể qua lưới, chưa đủ khoảng hở hoặc còn thiếu quan sát. Dùng SimRoom để tái tạo lỗi và dùng số tổng hợp f1214 để đối chiếu. Việc đo phòng theo bộ R có thể chuẩn bị song song.

| Gói | Kết quả phải bàn giao | Phụ thuộc | Công sức [estimate] |
|---|---|---|---:|
| W0 | Danh mục bằng chứng và mốc phát lại | Cây hiện tại, dữ liệu cục bộ | 2 ngày |
| W1 | Bản ghi quyết định chỉ đọc, kiểm tra sai phiên bản | W0 | 4 ngày |
| W2 | Đối chứng rút gọn và báo cáo bất định | W1 | 4 ngày |
| R | Khoảng hở đo độc lập cho cùng một chỉnh sửa | Vật và mốc xác minh được | 2-4 ngày |
| W3 | Định vị và chuyển động bị chặn có đối chứng | W1, W2 | 4-6 ngày |
| W4 | Báo cáo lập kế hoạch sau chỉnh sửa theo FR-E6 | W2, W3, dữ liệu và quyền chạy | 5-8 ngày |
| W5 | Kiểm định giá trị thêm của JEPA và chi phí dữ liệu | W4, tập giữ riêng | 5-9 ngày |
| W6 | Thử giao diện ngôn ngữ và đề xuất lệnh | Có tác vụ và dữ liệu phù hợp | Tách dự toán |

W0-W3 cần **14-16 ngày công kỹ thuật** [estimate]. Nếu đi đến hết W5, tổng là **24-33 ngày công kỹ thuật** [estimate], chưa tính R, W6, chờ dữ liệu và thời gian máy. Một người có thể kiêm các vai trò kỹ thuật. Khâu đo R cần giữ người đo độc lập với dự đoán.

Kết thúc W2 có thể dừng với kết quả nghiên cứu hữu ích. Không cần mở lượt GPU để hoàn thành phần này. Các nhánh mở rộng phải tuân thủ [giới hạn hiện tại](../memory/DECISIONS.md) về phòng thứ hai, trình xem và dữ liệu riêng tư.

## 2. Mười ngày công đầu tiên

Lịch dưới đây là [estimate] cho một kỹ sư quen mã World2. Mỗi hàng có thể được xem xét riêng. Mục tiêu chung là chạy thí nghiệm ở chế độ quan sát, giữ nguyên lệnh, quỹ đạo và báo cáo nghiệm thu mặc định.

| Ngày | Phần việc và điểm nối trong mã | Điều kiện hoàn tất |
|---|---|---|
| 1-2 · W0 | Kiểm tra phiên bản cảnh, lưới, quy tắc chặn và thời gian bằng [drive_breakdown](../src/world2/eval/drive_breakdown.py). Lưu danh sách đầu vào có băm. | Tách bản v3, f1214 và SimRoom. Nếu thiếu dữ liệu riêng, báo chưa kiểm tra f1214 và vẫn chạy được SimRoom. |
| 3-4 · W1 | Đề xuất `eval/decision_record.py`. Đọc [chương trình cảnh](../src/world2/proxy/program.py) và tệp chỉnh sửa, kiểm tra hệ trục, đơn vị, ID và vòng đời. | Đọc-ghi-đọc cho cùng nội dung. Thử sai băm, sai khung, ID đã xóa, giá trị không hữu hạn và phiên bản lạ. |
| 5-6 · W1 | Gắn bộ ghi bên ngoài vòng phát lại. Phân lớp lý do ở từng bước, tổng hợp theo lệnh và mục tiêu. | Bật và tắt ghi cho cùng vết hành động. Hai lớp mở rộng hợp lại trùng từng ô của lưới gốc. |
| 7-8 · W2 | Tạo cảnh cửa rộng, cửa sát biên, vật trên cao và sàn thiếu quan sát. So tâm ô, bao cả ô và vị trí chính xác. | Tái hiện ít nhất một phản ví dụ với tâm ô. Không có xác nhận trái với cách tính lưới trong các ca kiểm thử. |
| 9-10 · W2 | Đo chi phí với tư thế đã lưu và với nguồn tư thế tốn chi phí. Tách theo số ứng viên dùng chung. | Có bảng thời gian, số truy vấn thêm, số trường hợp chưa rõ, lý do sai và kết luận tiếp tục hoặc dừng. |

**Phạm vi thay đổi đề xuất.** Đặt bộ kiểm tra và định dạng thử nghiệm dưới `src/world2/eval/`, dữ liệu thử nhỏ dưới `tests/` và kết quả riêng dưới `out/`. Chưa thêm lệnh công khai, trường bắt buộc vào `SceneProgram`, hay phụ thuộc GPU. Nếu bỏ bộ ghi, pipeline hiện tại vẫn hoạt động như trước.

## 3. W1 · Bản ghi tối thiểu và ca kiểm thử

Ví dụ minh họa dưới đây dùng dữ liệu giả định của một cảnh tổng hợp. Đây là phần trích của một bản ghi sau khi đánh giá lưới. Hồ sơ đầu vào đầy đủ cần các băm và hệ tọa độ theo mục 11 của [tài liệu nghiên cứu](08-decision-sufficient-world-state.md).

```json
{
  "schema": "world2.decision/1",
  "source": {"scene": "synthetic-door", "revision": "after-settle"},
  "query": {"kind": "drive", "frames": 2, "fps": 12},
  "belief": {"scale": "synthetic", "yaw_bound_rad": null},
  "candidates": [{"id": "a1", "v_norm": 0.4, "w_norm": 0.0}],
  "verdict": {
    "grid": "deny",
    "reason": ["coverage_only"],
    "physical_clearance": "unknown",
    "next_observation": "floor_behind_object"
  }
}
```

Một ô thiếu mật độ quan sát làm lưới từ chối lệnh. Hệ chưa biết có vật cản thật hay không. Trường `null` ở đây cho biết chưa có cận sai số góc. Bộ kiểm tra toàn miền phải từ chối xác nhận nếu nó cần cận này.

| Ca kiểm thử đề xuất | Kết quả mong đợi |
|---|---|
| Đổi ID đã xóa hoặc dùng ID của lần dựng khác | Lỗi liên kết trước khi đánh giá. Không tự khớp bằng tên lớp. |
| Chỉ thay góc nhìn hiển thị | Giữ nguyên kết quả hình học với cùng tư thế vật và robot. |
| Vật sau ổn định khác vị trí yêu cầu | Tính lại lưới và ảnh đích từ trạng thái cuối, giữ liên kết với bản cha. |
| Đầu mút ngoài miền, ô thiếu phủ, hai lớp cùng chặn | Ba lý do phân biệt. Đếm một lần chặn đầu cho mỗi lệnh. |
| Chặn bước đầu nhưng vẫn quay | Khớp từng vị trí và hướng sau hai khung với bộ thực thi. |
| Bản ghi có nhãn tương lai | Bộ chọn chỉ đọc phần đầu vào tại thời điểm quyết định. Kiểm thử phát hiện đọc lén kết quả. |

Bộ kiểm tra nên kế thừa [kiểm thử phát lại](../tests/test_drive_breakdown.py) và [kiểm thử chỉnh sửa](../tests/test_edit_program.py). Mọi ví dụ trong kiểm thử tự động dùng dữ liệu tổng hợp.

## 4. W2 · Chứng minh lợi ích của trạng thái gọn

**Nhóm đề xuất phụ trách W2 gồm kỹ sư mô phỏng và người kiểm thử.** Dùng [Executor](../src/world2/sim/actions.py) để kiểm tra sự tương thích với lưới. Dùng khoảng cách liên tục tới hình học tổng hợp để phát hiện sai lệch của chính lưới. Hai phép kiểm tra này trả lời hai câu hỏi khác nhau.

### Ma trận đối chứng trên CPU

| Biến thay đổi | Đối chứng cố định | Phải báo cáo |
|---|---|---|
| Vị trí liên tục, tâm ô, toàn ô và truy vấn lại | Hướng, lệnh, lưới và điểm xuất phát gốc cho từng lượt | Số xác nhận nhầm, bỏ sót, chưa rõ, yêu cầu thêm vị trí |
| Ô sát biên, chuyển động lùi, đổi hướng và đứng yên | Cùng thứ tự cập nhật như bộ thực thi | Vị trí, hướng và số khung từ chối từng lệnh |
| Hình học thuần, độ phủ thuần, hợp hai lớp | Cùng phép chiếu, độ phân giải và cách mở rộng | Mất đầu mút, khác biệt đường thẳng và đường vòng |
| Dải sai số vị trí và hướng lồng nhau | Cùng tập lệnh, phiên bản cảnh và phép bao | Nới miền bất định không làm tăng số lệnh được xác nhận bằng cùng quy tắc |
| Vị trí có sẵn, tính một lần, dùng nhiều lần | Cùng tập ứng viên và tải nền | Thời gian toàn quyết định, số phép đo thực sự tránh được |

Đối chiếu với [mốc phát lại](results/living_room.decision-state.json) khi có đúng dữ liệu riêng. Phải khớp 1.729 lệnh, 154 lệnh từ chối ít nhất một bước và 1.370 lệnh qua phép kiểm tra toàn ô với hướng biết đúng. Khi lệch, tìm bước khác đầu tiên trước khi so tốc độ. Không dùng những con số này làm kỳ vọng cho SimRoom.

**Quy tắc dừng đề xuất.** Nếu có một xác nhận sai theo quy tắc lưới đã nêu, giữ bộ ghi để tìm lỗi và tắt đường rút gọn. Nếu phần đo chi phí không thắng cách trực tiếp khi tính đủ chi phí nguồn, giữ kiểm tra trực tiếp. Kết quả âm vẫn hoàn tất W2. Bản ghi nguồn và nguyên nhân có thể dùng tiếp cho W3.

## 5. R · Kiểm chứng một hành lang trong phòng thật

### Trước khi nhập bất kỳ số đo nào

Dùng [quy trình đã lập cho lần dựng v3](runbooks/living-room-verification.md) cùng [bộ tổng hợp quan sát](results/living_room.observed-edit.json). Nhóm phân tích giữ riêng khóa ánh xạ, dự đoán và các băm. Người đo chỉ nhận sơ đồ đã đăng ký mốc, thông tin nhận diện vật, hai trạng thái cần phân biệt và bản sao biểu mẫu trống đã trộn thứ tự.

1. **Xác minh điều kiện đo.** Nhận đúng vật 20 trên bản v3 gốc, xác minh hai vị trí của nó, điểm tựa, chiều cao thân, các mốc độc lập và cách chuyển sang hệ phòng. Vật 64 chỉ giữ làm ca mô phỏng. Chưa xác minh được thì để trống.
2. **Giữ nguyên bộ R.** Có 24 cặp, 38 đầu mút khác nhau và 48 trạng thái trước/sau. Các biến thể ngưỡng 0,005 bất đồng ở 8 trạng thái. Hai biến thể 0,025 loại hết đầu mút ở bộ này. Ghi mức từ chối thay vì tính chúng là đúng hoặc sai.
3. **Đo độc lập.** Mỗi trạng thái cần hai số đọc khoảng hở nhỏ nhất dọc toàn đoạn trong chiều cao thân. Ghi sai số gồm cả đăng ký mốc. Cả hai cận dưới trên 0,35 m mới ghi thông. Cả hai cận trên dưới 0,35 m mới ghi chặn. Bằng ngưỡng, mâu thuẫn hoặc thiếu thì giữ chưa rõ.
4. **Khóa và đối chiếu.** Dùng [room_survey](../experiments/room_survey.py) với `--reference` trên bản điền và [single_room](../experiments/single_room.py) để ghép kết quả bằng khóa gốc. Không sinh lại khóa sau khi phát phiếu. Lưu báo cáo tổng hợp và số chưa đo kèm nguyên nhân.

**Thử H2 sau khi có nhãn.** Lập một bộ hành lang mới độc lập với R. Trên cùng ngân sách, so ba cách chọn vị trí đo tiếp theo, gồm chọn nơi có thể đổi kết luận, nơi mật độ thấp nhất và chọn ngẫu nhiên. Chỉ mở dữ liệu của điểm được chọn. Dùng bộ nhãn kiểm tra riêng để đếm số quyết định đúng tăng thêm trên mỗi phút khảo sát. Nếu chưa có bộ nhãn này, giữ H2 ở trạng thái chưa kiểm chứng.

**Điểm dừng.** Chưa có số đo vật lý. Nếu một đường đo là chặn lại được báo thông, điều tra nguyên nhân trước khi nới vùng đi được. Nếu số đo không phân biệt các biến thể, giữ nguyên trạng thái chờ. Chỉ xem xét phòng thứ hai hay công tắc trình xem sau đối chiếu độc lập có khả năng phân biệt và quyết định của chủ dự án.

## 6. W3 · Định vị và phục hồi khi bị chặn

**Nhóm đề xuất phụ trách W3 gồm kỹ sư thị giác và kỹ sư lập kế hoạch.** Mục tiêu là tách lỗi ước lượng tư thế khỏi lỗi dự báo lệnh. W3 có thể bắt đầu bằng dữ liệu đã lưu và cảnh tổng hợp khi bộ R chưa có nhãn.

### Nhánh định vị

[Đánh giá ảnh thật](../src/world2/eval/relocalize_real.py) đã có đối chứng dùng ảnh dựng ở tư thế tham chiếu và trường hợp không làm lệch điểm bắt đầu. Giữ nguyên các lệch ban đầu trên cả hai nguồn. Ghi điểm thật có nằm trong miền tìm kiếm, thứ hạng của điểm gần nhất, bước đổi vị trí và mức cải thiện so với đứng yên.

Nếu điểm gần đúng không có trong danh sách, sửa cách đề xuất tư thế trên tập phát triển. Nếu có nhưng xếp thấp, kiểm tra [cách chấm khớp ảnh](../src/world2/eval/relocalize.py), độ phân giải, cân bằng sáng và vùng ảnh dùng để chấm. Chỉ quy lỗi bổ sung cho chênh lệch ảnh thật khi đối chứng ảnh dựng hoạt động. Phép đo chính thức theo ADR-048 giữ nguyên.

### Nhánh chuyển động

| Mốc đối chiếu | Điều cần làm |
|---|---|
| [S2 trên room](03-eval-plan.md) có 79/80 đích với nhánh dự báo chặn và 78/80 khi bỏ nhánh. Khoảng 95% của chênh lệch số đích khi bỏ là từ -4 đến +2. | Tuân theo [S2 mục 6.6](specs/S2-blocked-motion.md). Chênh một đích chưa giải quyết quyết định giữ hay bỏ. |
| Trên f1214, 7/7 đường không có góc trung gian thành công. Cả 3 đường có 7 góc đều thất bại. | Tách theo độ dài, góc, chuyển động lùi và số lần bị chặn liên tiếp. Giữ các đường thất bại trong mẫu. |
| Đánh giá vòng kín và ngoại tuyến lệch nhau. | Báo cả nhãn một bước và hai bước, độ chính xác khi báo chặn, độ bao phủ ca chặn và số mục tiêu có ca dương. |

Dừng ở báo cáo nguyên nhân nếu thiếu mục tiêu độc lập hoặc ngân sách S2 đã hết. FR-C5 vẫn mở. Mọi thay đổi quy tắc mặc định cần đi theo quy trình quyết định hiện hành.

## 7. W4 · Lập kế hoạch sau khi dời vật

[FR-E6 trong PRD](05-prd.md) yêu cầu báo cáo A* và bộ lập kế hoạch dựa trên đặc trưng ẩn trong cảnh đã sửa, giữ nguyên bộ dự báo học từ cảnh gốc. [Kế hoạch đặt vật của S3](../src/world2/eval/edit_plan.py) hỗ trợ chuẩn bị chỉnh sửa. W4 bổ sung phép thử đi tới đích sau khi vật đã ổn định.

### Quy trình từng cặp

1. Chốt chương trình cảnh cha, tệp chỉnh sửa, băm trọng số, cấu hình bộ mã hóa, danh sách đích và hạt giống. Tạo bản không chỉnh sửa chạy cùng thời gian ổn định để phát hiện chuyển động nền.
2. Dựng lại hình học, lưới và ảnh mục tiêu cho mỗi trạng thái cuối. Giữ riêng sàn mới lộ chưa từng quan sát. Ghi lại vật phụ dịch chuyển, đầu mút mất hiệu lực và các trường hợp mất đường.
3. Chạy [đối chứng lập kế hoạch](../src/world2/eval/planning_eval.py) trên tập yêu cầu gốc và báo riêng phần có đầu mút hợp lệ ở cả hai trạng thái. Dùng cùng điều kiện đầu và ngân sách khung cho từng cặp.
4. Lưu mức thay đổi trước và sau theo từng mục tiêu, gồm khoảng cách gần nhất, số bước bị chặn, độ trôi tư thế, chi phí và nguyên nhân kết thúc.

| Nhánh | Thông tin cho phép | Câu hỏi |
|---|---|---|
| A* thực thi | Tư thế thật, lưới của đúng trạng thái | Một bộ điều khiển hình học đi được tới đâu? |
| Bộ lập kế hoạch lai, tư thế thật | Cùng tư thế thật và ngân sách | Khi bỏ sai số định vị, bộ chọn chuỗi còn lợi ích gì? |
| Bộ lập kế hoạch lai, nhánh chính | Ước lượng chuyển động và định vị lại theo cấu hình | Hệ hoàn chỉnh suy giảm bao nhiêu sau chỉnh sửa? |

Để có mốc dễ đối chiếu, phát lại giao thức f1214 với 20 mục tiêu, tối đa 40 quyết định hai khung ở 12 Hz và bán kính đích 0,5 m. FR-C3 yêu cầu ít nhất 50% trong 20 mục tiêu với tư thế ước lượng, báo kèm A* thực thi. W4 báo thay đổi theo cặp riêng cho cảnh đã sửa.

**Điều kiện bàn giao.** Có cả kết quả thuận lợi lẫn bất lợi cho từng nhánh và xác nhận trọng số không đổi. Giữ nguyên thước đo FR-C3 của phiên bản hiện hành. Nếu chưa có quyền chạy hoặc thiếu dữ liệu, chỉ bàn giao giao thức và kiểm thử tổng hợp, ghi rõ FR-E6 chưa đo.

## 8. W5 · JEPA có cải thiện quyết định không?

**Nhóm đề xuất phụ trách W5 gồm kỹ sư học máy và người đánh giá độc lập.** Chỉ đề nghị tính toán nặng sau khi có kết quả W4, một lỗi cụ thể cần giải quyết và tập kiểm tra mới. Giữ nguyên W4 làm kết quả đo chuyển giao từ cảnh gốc. Mọi huấn luyện lại của W5 thuộc thí nghiệm riêng.

### So sánh trước khi mở rộng mô hình

Trên f1214 với tư thế thật, [hai nhánh cùng tới đích ở 12/20 mục tiêu](results/living_room.decision-state.json). A* thắng riêng 4, bộ lai thắng riêng 3 và cả hai cùng trượt 1. Chọn nhánh đúng sau khi xem kết quả sẽ đạt 19/20. Đây là cận trên hậu nghiệm nếu chỉ chọn một trong hai lần chạy cho từng mục tiêu. Nó không mô tả một bộ chọn có thể triển khai.

| Bước | Thiết kế | Quyết định sau đo |
|---|---|---|
| Chấm cùng ứng viên | So hình học, thêm điểm ẩn, tráo điểm ẩn và bỏ nhánh dự báo chặn. Giữ nguyên đường tham chiếu A*, điểm trung gian, tập hợp lệ và tư thế. | Chỉ thử vòng kín nếu phần xếp hạng có tín hiệu vượt đối chứng bị tráo. |
| Chạy vòng kín | Cùng mục tiêu, ngân sách khung và hạt giống. Báo riêng trường hợp không tạo được ứng viên tốt. | Nếu điểm tốt hơn nhưng hành trình kém, xem độ trễ và phân bố ứng viên trước khi tăng mô hình. |
| Đo nhu cầu dữ liệu | Dùng 10%, 25%, 50%, 100% quỹ đạo huấn luyện lồng nhau [estimate]. Cố định tập kiểm tra và bộ mã hóa. | So số quỹ đạo để đạt cùng mục tiêu đã chốt. Không suy ra số giờ trình diễn người thật. |

Chia theo quỹ đạo trước khi cắt cửa sổ thời gian. Giữ riêng đối tượng chỉnh sửa và tuyến kiểm tra. Báo chi phí tiền huấn luyện được thừa hưởng, công sinh dữ liệu, giờ GPU và độ lệch giữa các hạt giống. Nếu chưa có tập đủ độc lập, kết luận còn thăm dò.

Chỉ khi lỗi do biểu diễn thiếu thông tin điều khiển đã được phân lập, mới cân nhắc thử thêm nhiệm vụ dự đoán hành động hoặc căn chỉnh trạng thái như [nghiên cứu JEPA có ràng buộc vật lý](https://arxiv.org/abs/2609.03565).

## 9. W6 · Khi nào nên dùng VLM và VLA?

### VLM cho mục tiêu có thể xác minh

Bắt đầu bằng một tập yêu cầu ngắn có câu đồng nghĩa, vật cùng loại, vật bị che, hướng tương đối và mục tiêu không tồn tại. Gán nhãn tập ID chấp nhận được, hệ trục và các trường hợp cần hỏi lại. Chia tập theo cảnh và cách diễn đạt để tránh lặp mẫu. So bộ chọn tay, luật từ khóa và VLM trên cùng phiên bản cảnh.

Chấm tỷ lệ chọn đúng vật, vi phạm đơn vị, số lần tự chọn khi câu mơ hồ, tỷ lệ hỏi lại hợp lý và tỷ lệ đến đích sau khi thay duy nhất bộ hiểu lệnh. Khi câu giải thích hay hơn nhưng lựa chọn không tiến bộ, giữ VLM trong vai trò diễn giải. Mọi kết quả phải qua bộ kiểm tra kiểu dữ liệu.

### VLA cho hành động tương thích với thân robot

| Điều kiện vào | Thử nghiệm nhỏ nhất | Điều kiện ngừng |
|---|---|---|
| Có dữ liệu quan sát, chỉ dẫn và lệnh đế cùng mốc thời gian | Chuẩn hóa về cùng tốc độ, đơn vị, khung và thời lượng. Phát lại lệnh đã biết trong SimRoom. | Không tái hiện được chuyển động tham chiếu hoặc thiếu đồng bộ. |
| Chính sách cho phép sinh nhiều chuỗi khả thi | So với A* và CEM trên cùng ngân sách chuỗi và thời gian. Dùng chung bộ kiểm tra. | Không tăng tỷ lệ có phương án tốt, tốn thêm thời gian hoặc dựa vào thông tin đặc quyền. |
| Có thể phát hiện lệnh cũ | Cố ý gây trễ, thay trạng thái giữa chừng, yêu cầu hủy đoạn còn lại và lập kế hoạch lại. | Lệnh vẫn chạy sau khi bản đồ, mục tiêu hoặc phiên bản cảnh đổi. |

**Phạm vi.** W6 là nhánh tùy chọn. Chưa có nhu cầu hay ngân sách được duyệt cho việc huấn luyện VLA riêng. Trước khi cân nhắc phải chứng minh nút thắt nằm ở khâu đề xuất lệnh. Một VLA cho tay gắp cần bộ mô phỏng tiếp xúc và dữ liệu phù hợp với tay gắp.

## 10. Giao thức quyết định tiếp tục hay dừng

Trước mỗi đợt đánh giá mới, lưu một bản kế hoạch có băm. Chốt tập phát triển, tập kiểm tra chưa dùng, mục tiêu chính, dấu của chênh lệch, chi phí tối đa, điều kiện thiếu dữ liệu và số lần được quyền thử. Bộ f1214 đã dùng để hình thành giả thuyết nên chỉ làm mốc phát lại.

| Câu hỏi | Đại lượng chính đề xuất | Cách xử lý kết quả |
|---|---|---|
| W2 có đáng bật? | Chênh lệch thời gian mỗi quyết định với cùng kết luận hợp lệ | Giữ đường trực tiếp nếu khoảng bất định còn bao gồm không cải thiện hoặc có thêm xác nhận sai. |
| R giúp phân biệt biến thể? | Bảng theo cặp cho từng dự đoán bất đồng có nhãn đo xác định | Một phản ví dụ đủ để điều tra. Chưa dùng mẫu chọn có chủ đích để xếp hạng chung. |
| W4 chuyển được tới cảnh sửa? | Tỷ lệ tới đích và số đầu mút mất hiệu lực trên cùng yêu cầu | Báo cả mức suy giảm. Hoàn thành phép đo dù không tăng tỷ lệ thành công. |
| W5 thêm giá trị? | Chênh lệch số mục tiêu tới đích và chi phí trên tập kiểm tra mới | Chỉ đề xuất mở rộng khi cải thiện vượt mức thực tiễn đã chốt, không tăng rủi ro và còn trong ngân sách. |

### Cách đọc một thử nghiệm nhỏ

Đề xuất lấy mẫu lại theo cặp mục tiêu 2.000 lần, dùng khoảng phân vị 95% và cố định hạt giống [estimate], tương tự cách báo cáo [S2](03-eval-plan.md). Khi nhiều đường chia sẻ cùng hành lang, lấy cụm theo hành lang. Với rất ít cụm, công bố từng cặp và mức thay đổi khi bỏ từng cụm, tránh diễn giải khoảng hẹp thành đảm bảo.

Một mục tiêu trên 20 đổi tỷ lệ 5 điểm phần trăm. Muốn phát hiện cải thiện nhỏ hơn cần thiết kế cỡ mẫu theo tỷ lệ cặp bất đồng và mức cải thiện tối thiểu có giá trị. Để chủ sản phẩm chốt mức này trước khi mở nhãn. Kết quả chưa đủ sức phân biệt giữ ở trạng thái chưa kết luận.

## 11. Quan hệ với phiên bản và ngân sách World2

Theo [ADR-052](../memory/DECISIONS.md#adr-052--360-first-for-installation-phones-for-scale-2026-12-16),
ưu tiên dựng cảnh ban đầu bằng camera 360°, sau đó mở rộng bằng điện thoại. Chủ dự án đã
chấp thuận việc phân bổ cho từng phiên bản dưới đây ([ADR-054](../memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16)). Các gói W0–W6 giữ nguyên.

| Mốc trong [PRD](05-prd.md) | Kết quả nghiên cứu hỗ trợ | Giới hạn |
|---|---|---|
| v1.0 · S1–S6 | W0–W3 giúp truy nguồn lỗi S2, S3 và S4. Theo [ADR-053](../memory/DECISIONS.md#adr-053--installation-and-pilot-exits-2026-12-16), [S6](specs/S6-360-footage.md) dựng một khu vực có đo kiểm cho chủ dự án. Khu vực đó là phòng khách hiện tại, dùng nội bộ. FR-E8 báo cáo số đích đạt được, thay đổi đường đi và lý do từ chối khi chạy A* trên cùng các cặp điểm trước và sau chỉnh sửa. | Giữ riêng đối chứng S4 và bằng chứng S6. Không thay báo cáo gốc bằng ứng viên. Nếu kết quả phụ thuộc C3 B, báo cáo phải nêu rõ ngoại lệ đã được ADR-054 chấp thuận theo PRD §8. |
| v1.1 · S6b, FR-F4, FR-F5, FR-E6 | [S6b](specs/S6b-phone-at-scale.md) thử dựng cảnh ở nơi thứ hai bằng điện thoại, kiểm tra thay đổi và đo tỷ lệ từng nơi. FR-E6 so sánh A* với bộ lập kế hoạch ẩn sau chỉnh sửa, giữ nguyên bộ dự báo gốc. | Nếu thử nghiệm đúng quy trình và an toàn, có thể ghi nhận quyết định không mở rộng. Thiếu bằng chứng hoặc lỗi an toàn vẫn chặn phát hành. Chỉ mở rộng khi đạt yêu cầu chất lượng, giảm số lượt khảo sát trên mỗi nhiệm vụ và chi phí trên mỗi kết quả đã xác minh. |
| v2.0 · S7, S8 | Dùng nguồn từng vùng để phân biệt đã nhìn thấy, chưa biết và do mô hình sinh. | Sàn chưa rõ vẫn bị chặn theo [S7](specs/S7-few-view-worlds.md). Phần sinh thêm giữ nhãn theo [S8](specs/S8-single-image-worlds.md). |
| Nhánh robot thật | Giữ tương thích chương trình cảnh, lưới, lệnh và tọa độ để tái sử dụng. | Phải có PRD riêng sau v1.0, kiểm tra tỷ lệ, đo định vị ảnh thật, thiết bị và người chịu trách nhiệm an toàn. |

### Giới hạn vận hành

Theo NFR-1, ngân sách tham chiếu cho cảnh dày hoặc 360° là tối đa 6 giờ GPU, ít góc nhìn 8 giờ và ảnh đơn 12 giờ [estimate], chưa tính bộ tinh chỉnh hình ảnh. Mốc của S6 là tạm tính đến khi chạy thử vì có thể có 1.440 góc nhìn [estimate], so với 610 khung hình và 3,0707 giờ của f1214. Muốn tăng mốc này cần có ADR. Không mặc nhiên cấp thêm số giờ này cho từng nhánh thí nghiệm.

Máy Mac dùng cho điều phối và kiểm tra nhẹ. Công việc nặng theo [quy trình Kaggle riêng tư](runbooks/kaggle-run.md) trong phạm vi đã duyệt. Chưa có quyền chạy GPU mới. Ước tính trước số cấu hình, thời gian thử ngắn, lưu điểm tiếp tục và chi phí còn lại. Khi vượt ngân sách, cắt W6 rồi các biến thể huấn luyện W5 trước khi giảm chất lượng đối chứng.

Theo NFR-4, ảnh phòng, tệp Gaussian, tọa độ khảo sát, quỹ đạo và trọng số giữ ngoài Git. Chỉ lưu số tổng hợp, định nghĩa phép đo, phiên bản và băm cần thiết để kiểm toán.

## 12. Bàn giao và quản lý rủi ro

### Những việc vẫn chặn quyết định phát hành

Theo [kiểm tra ứng viên f1214](runbooks/living-room-verification.md), chênh lệch chất lượng sau tiếp tục huấn luyện vẫn vượt 0,10 dB. IoU mặt nạ là 0,49436 so với 0,50. Xác nhận PLY mới, quyết định về đường bao SimRoom và bằng chứng kiểm tra mã nguồn vẫn có quy trình riêng. Một kết quả lập kế hoạch tốt không đóng được các mục này.

| Rủi ro | Người xử lý đề xuất | Biện pháp và cách quay lại |
|---|---|---|
| Dùng nhầm cảnh, sai tỷ lệ hoặc ID | Kỹ sư tái tạo | Từ chối ghép, phục hồi băm gốc, đo lại mốc và kiểm tra ảnh đăng ký riêng tư. |
| Tăng tỷ lệ thành công bằng cách loại ca khó | Người đánh giá | Công bố số yêu cầu ban đầu, số bị loại và các cặp chung. Chạy lại trên danh sách cố định. |
| Rò rỉ nhãn, tư thế thật hoặc dữ liệu tương lai | Kỹ sư học máy | Cô lập dữ liệu chấm, thử làm nhiễu nhãn tương lai, hủy kết quả bị ảnh hưởng. |
| Chậm vòng lặp, giảm độ tin cậy | Kỹ sư lập kế hoạch | Tắt nhánh bổ sung, dùng đường gốc, xác nhận vết chạy giống mốc W0. |
| Lẫn nghiên cứu với nghiệm thu | Chủ sản phẩm | Gắn trạng thái thử nghiệm, tách báo cáo, chỉ sửa quy tắc khi có quyết định được ghi nhận. |

### Điều kiện giao một thay đổi mã trong tương lai

Mỗi gói nộp kèm mục tiêu, manifest, đầu vào có băm, trường hợp thất bại, kết quả so cặp, chi phí và cách tắt. Dùng `make check-fast` khi phát triển. Chạy `make check` trước commit cần ghi nhận và `make e2e-cpu` trước PR. Khi thay đổi phụ thuộc GPU, kiểm tra bằng quy trình thử nhỏ được phép. Cập nhật đặc tả chịu ảnh hưởng cùng thay đổi mã.

**Quyết định trước mắt.** Xây W0-W2, chuẩn bị R và giữ W3 ở mức phân tích nguyên nhân. Chỉ cân nhắc thêm mô hình sau khi đã chỉ ra loại quyết định mà mô hình có thể cải thiện, dữ liệu dùng để kiểm tra và chi phí được chấp nhận.
