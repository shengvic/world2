# Trạng thái thế giới đủ cho quyết định trong World2

- **Status** Nghiên cứu và đề xuất kiến trúc, bản 1.0. Dựa trên cây làm việc của World2 ở `main`, HEAD `1f834eb`, gồm cả các báo cáo nghiên cứu cục bộ chưa được đưa vào commit. Chưa phải đặc tả đã duyệt.
- **Last updated** 2026-12-16
- **Related** [Roadmap triển khai](09-world-state-roadmap.md), [nghiên cứu căn phòng](07-spatial-intelligence-research.md), [kiến trúc](01-architecture.md), [PRD](05-prd.md), [số liệu chẩn đoán](results/living_room.decision-state.json).

## 1. Một câu hỏi đủ nhỏ để kiểm chứng

**Sau khi dời một vật chắn lối, World2 có đủ bằng chứng để nói robot có thể đi thẳng qua, phải đi vòng hay cần quan sát thêm?** Đây là phép thử đầu tiên cho giả thuyết về một biểu diễn chung giữa thị giác, ngôn ngữ, dự báo và mô phỏng. Nó đòi hỏi nhận đúng vật, biết kích thước theo mét, theo dõi tác động của chỉnh sửa và giải thích được một lần từ chối.

Đề xuất giữ `SceneProgram` làm hồ sơ bền vững của cảnh. Mỗi quyết định đọc một phần hồ sơ theo mục tiêu, hình dạng robot và khoảng thời gian cần dự báo. Phần này mang theo nguồn bằng chứng, sai số, phiên bản và cách yêu cầu thêm dữ liệu. Ảnh gốc, lưới và đặc trưng học được vẫn có thể được truy vấn khi một chi tiết nhỏ làm đổi kết luận.

| Phát hiện | Ý nghĩa đối với World2 |
|---|---|
| Quy vị trí về tâm ô làm bỏ sót 77 trong 154 lệnh có bước bị từ chối. | Hai vị trí chung một ô đôi khi cần hai quyết định khác nhau. |
| Xét toàn bộ ô xác nhận được 1.370 trên 1.729 lệnh theo quy tắc lưới khi biết đúng ô và hướng. | Có thể trả lời một phần câu hỏi bằng thông tin thô và giữ phần còn lại ở trạng thái chưa rõ. |
| Khi đã có vị trí chính xác, kiểm tra trực tiếp nhanh hơn trên CPU. | Chỉ nên trả chi phí rút gọn nếu tránh được một phép đo hoặc suy luận thực sự đắt. |
| Chưa có nhãn độc lập cho thí nghiệm dời vật trong phòng. | Việc cần làm tiếp theo là đối chiếu với khoảng hở đo được. |

Các số trên đến từ [phát lại một cảnh mô phỏng](results/living_room.decision-state.json). Mục 6-9 trình bày mẫu số, đối chứng và giới hạn. Mục 10-14 mô tả kiến trúc và can thiệp. Mục 15-16 đặt điều kiện bác bỏ giả thuyết. Mục 17-18 đưa ra một ví dụ Python độc lập và xét khả năng mở rộng sang thao tác với ly nước. [Roadmap](09-world-state-roadmap.md) chuyển các câu hỏi này thành công việc kỹ thuật.

> **Khuyến nghị đầu tư.** Bắt đầu bằng bản ghi quyết định chỉ đọc và phép đo khoảng hở có đối chứng. Chỉ thêm mô hình học khi nó cải thiện một quyết định đã có cách chấm độc lập.

## 2. Bốn hướng nghiên cứu giao nhau ở đâu?

Mô hình thị giác và ngôn ngữ (VLM) kết nối ảnh với văn bản. Mô hình thị giác, ngôn ngữ và hành động (VLA) còn đưa ra lệnh cho một loại robot cụ thể. JEPA (Joint Embedding Predictive Architecture) mô tả cách học dự báo trong không gian biểu diễn. Real2Sim2Real mô tả chu trình xây mô phỏng, sử dụng nó rồi đối chiếu với thực tế. Một hệ có thể dùng cả bốn.

| Hướng | Câu hỏi mà mô hình hoặc quy trình trả lời | Đầu ra có ích cho World2 | Điểm cần kiểm tra riêng |
|---|---|---|---|
| VLM, LLM | Người dùng nói tới vật nào và muốn đạt trạng thái gì? | Tập ID ứng viên, quan hệ và điều kiện hoàn thành | Chọn đúng vật khi có nhiều vật giống nhau, hệ trục và đơn vị |
| VLA | Với quan sát và chỉ dẫn này, nên thử hành động nào? | Một hay nhiều chuỗi lệnh có thời hạn, gắn với loại robot | Miền hành động, độ trễ, trạng thái ngoài dữ liệu trình diễn |
| JEPA | Biểu diễn quan sát tiếp theo có thể như thế nào? | Với mô hình có điều kiện hành động, dự báo và điểm so sánh chuỗi lệnh | Độ nhạy với hành động, nhiễu thị giác và sai số tích lũy |
| Real2Sim2Real | Kết luận trong mô phỏng thay đổi ra sao khi đối chiếu với phòng thật? | Tham số có nguồn, phép thử đối sánh, sai lệch và phạm vi hiệu lực | Tỷ lệ, nhận dạng tham số, tiếp xúc, độ tin cậy của chuẩn đo |

[SpatialVLM](https://arxiv.org/abs/2401.12168) cho thấy mô hình thị giác-ngôn ngữ có thể học ước lượng định lượng. Một câu trả lời đúng trung bình vẫn cần được đối chiếu với sai số cho phép ở đúng khe cửa. [π0.5](https://arxiv.org/abs/2504.16054) kết hợp dự đoán mục tiêu con và hành động mức thấp trong cùng hệ. Bằng chứng này làm yếu lập luận rằng các hướng đang tất yếu tách rời.

[OpenVLA](https://openvla.github.io/) ban đầu mã hóa một hành động thao tác bảy chiều. [OpenVLA-OFT](https://arxiv.org/abs/2502.19645) nghiên cứu giải mã song song, hành động liên tục và dự đoán cả đoạn. Độ dài đoạn, số lần gọi mô hình và tần số sửa lệnh bằng phản hồi là ba đại lượng riêng. [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339) cho thấy cần tính cả độ trễ khi nối các đoạn lệnh.

## 3. Từ công trình đã công bố đến giả thuyết mới

### Những thành phần đã có tiền lệ

[Mundo](https://mundo-world-model.github.io/) kết hợp biểu diễn cảnh có thể chỉnh sửa, mô phỏng và sinh hình ảnh. [ConceptGraphs](https://arxiv.org/abs/2309.16650) tổ chức thông tin 3D theo vật thể và quan hệ có thể truy vấn bằng ngôn ngữ. [ReKep](https://arxiv.org/abs/2409.01652) chuyển yêu cầu thao tác thành các ràng buộc trên điểm đặc trưng để bộ tối ưu giải. Vì thế, ghép một đồ thị 3D với VLM chưa đủ tạo nên đóng góp nghiên cứu riêng.

| Nguồn | Kết quả có thể kế thừa | Phép thử còn thiếu cho World2 |
|---|---|---|
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) | Học từ video quy mô lớn, sau đó học dự báo có điều kiện hành động với dữ liệu robot. | Lệnh khác nhau trên cùng cảnh có được xếp đúng sau khi dời vật? |
| [360°-JEPA](https://arxiv.org/abs/2612.22573) | Học tính nhất quán theo tia nhìn khi quay quanh một tâm camera. | Tịnh tiến camera gây che khuất và thị sai. Tỷ lệ mét vẫn cần mốc ngoài. |
| [PIN-WM](https://roboticsproceedings.org/rss21/p153.html) | Tương tác có thể giúp nhận dạng tham số vật lý cho mô phỏng. | Tương tác nào tách được ảnh hưởng của khối lượng, ma sát và sai số hình học? |
| [SIMPLER](https://arxiv.org/abs/2405.05941) | Đối chiếu hiệu năng và thứ hạng chính sách trong mô phỏng với ngoài đời. | Có giữ được thứ tự tốt xấu giữa hai cách xác định lối đi trên cùng hành lang đã đo? |

### Chỗ có thể đóng góp

Hai bản thảo [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235) và [Invariance Is Not Enough](https://arxiv.org/abs/2612.07779) gợi ý tách chất lượng tập hành động ứng viên khỏi khả năng xếp hạng của mô hình. Đặc trưng có thể giữ thông tin hữu ích để giải mã vị trí, trong khi khoảng cách tới ảnh đích lại thay đổi mạnh theo vật gây nhiễu.

**Giả thuyết nghiên cứu của World2** là có thể chỉ ra lúc nào một mô tả thô giữ được quyết định, lúc nào phải truy vấn chi tiết hơn và phép đo nào đáng làm. Bằng chứng cần gồm sai số, chi phí và các trường hợp từ chối. Những công trình trên định hướng thiết kế thí nghiệm. Kết quả của họ không được chuyển thành chỉ tiêu nghiệm thu của World2.

## 4. Định nghĩa thế nào là đủ thông tin?

Gọi `h` là lịch sử quan sát và hành động đến hiện tại. Truy vấn `q` xác định mục tiêu, thân robot, tập chuỗi hành động ứng viên, chân trời dự báo, ràng buộc và phiên bản môi trường. Biểu diễn `s = f(h, q)` gom các lịch sử mà hệ coi là tương đương cho truy vấn này. Một ảnh có thể bỏ qua vân gỗ để kiểm tra đường đi nhưng lại cần vân gỗ để định vị camera.

Cách đặt vấn đề kế thừa [Sakçak và cộng sự](https://arxiv.org/abs/2308.09041) về thông tin tối thiểu cho từng tác vụ, [Kaelbling và Lozano-Pérez](https://dspace.mit.edu/entities/publication/a08d58a1-ff3e-4839-b03e-66a67f86a7c7) về lập kế hoạch dưới bất định và [nguyên lý tương đương giá trị](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3bb585ea00014b0e3ebe4c6dd165a358-Abstract.html). Tiêu chí dưới đây là đề xuất thực nghiệm riêng cho World2.

### Hai điều kiện có thể kiểm tra

1. **Tính khả thi.** Nếu hệ xác nhận một lệnh được phép, lệnh phải hợp lệ cho mọi trạng thái còn phù hợp với bằng chứng và giả định đã nêu. Nếu có hai trạng thái cho kết quả trái nhau, hệ cần tách lớp trạng thái hoặc trả lời chưa rõ.
2. **Chất lượng lựa chọn.** Trong tập hợp lệ, gọi `J(h,a)` là chi phí tham chiếu, càng thấp càng tốt. Với lệnh đã chọn `a_s`, đo tổn thất `J(h,a_s) - min_a J(h,a)`. Tổn thất phải nằm trong giới hạn đã định trước cho tác vụ. Báo riêng trường hợp không có lệnh khả thi hoặc hệ từ chối.

Nếu điểm xấp xỉ của **mọi** ứng viên lệch tối đa ε và tập hợp lệ giữ nguyên, tổn thất tối đa là 2ε. Thật vậy, điểm thật của lệnh được chọn cao hơn điểm ước lượng của nó nhiều nhất ε. Điểm ước lượng đó không cao hơn điểm ước lượng của lệnh tối ưu, vốn lệch tối đa ε nữa. Sai số dự báo đặc trưng trung bình không cung cấp cận này.

> **Tối giản là một phép thử loại bỏ.** Bỏ từng trường, đo số quyết định đổi, sai số và chi phí. Chỉ giữ phần rút gọn khi các điều kiện còn đúng trên miền đã công bố. Chưa có chứng minh tối giản toàn cục.

## 5. World2 đã có những thành phần nào?

[Kiến trúc hiện hành](01-architecture.md) đã tách biểu diễn hình ảnh, hồ sơ vật thể và diễn biến theo thời gian. Phần còn thiếu là cách truy ngược một quyết định về đúng phiên bản cảnh, bằng chứng và giả định. Bảng này mô tả mã của cây làm việc tại thời điểm nghiên cứu.

| Thành phần đang có | Điều có thể tái sử dụng | Giới hạn khi suy luận |
|---|---|---|
| [SceneProgram v1](../src/world2/proxy/program.py) | ID, tư thế, kích thước đầy đủ của hộp, hình dạng, loại chuyển động, khớp, khối lượng và ma sát. | ID ổn định trong cùng dòng chỉnh sửa. Cùng số ID ở lần dựng khác có thể chỉ vật khác. |
| [Camera và tái tạo](01-architecture.md) | Ngoại tại OpenCV từ thế giới sang camera. Trục camera sang phải, xuống dưới, ra trước. Thế giới hướng z lên, sàn z bằng 0. | Đơn vị lưu là mét. Tỷ lệ dựng từ ảnh cần kiểm chứng bằng chiều dài đo độc lập. |
| [Chỉnh sửa](../src/world2/proxy/edit.py) và [mô phỏng](../src/world2/sim/world.py) | Kiểm tra hàm băm cảnh gốc, sinh chương trình mới, cho vật ổn định trong MuJoCo. | Vị trí yêu cầu, vị trí sau ổn định và vị trí đo ngoài đời là ba kết quả riêng. |
| [Bộ tổng hợp ảnh](../src/world2/render/compositor.py) | Đưa các Gaussian của vật theo tư thế mới và tạo ảnh quan sát. | Ảnh đẹp sau chỉnh sửa có thể che khuất sai lệch hình học. |
| [Bộ mã hóa](../src/world2/jepa/encoder.py), [bộ dự báo](../src/world2/jepa/predictor.py) và [bộ lập kế hoạch](../src/world2/jepa/planner.py) | Dự báo đặc trưng theo lệnh, ước lượng tư thế, kết hợp chi phí trong tìm kiếm CEM. | Khoảng cách trong không gian ẩn chưa được hiệu chuẩn thành xác suất va chạm. |

Trên f1214, bộ mã hóa V-JEPA 2 trích đặc trưng cho 300 quỹ đạo mô phỏng. World2 huấn luyện bộ dự báo riêng từ các đặc trưng và lệnh, chia dữ liệu theo quỹ đạo. Con số 300 là quy mô của [lần chạy trong phòng này](results/living_room.campaign.json). Nó không mô tả quy mô tiền huấn luyện bộ mã hóa.

[Thư viện thuộc tính mẫu](../src/world2/proxy/priors.py) gán cho lớp ghế khối lượng 6 kg và hệ số ma sát trượt 0,6. Các số này là giả định theo lớp. Đổi nhãn thành “ghế kim loại” chưa tạo ra một phép cân mới. Quy ước quaternion `wxyz`, góc radian và thời gian giây phải được giữ khi trao đổi trạng thái giữa các thành phần.

## 6. Ba tập bằng chứng cần đọc riêng

### Báo cáo chính thức và ứng viên so sánh

[Báo cáo điện thoại đã lưu](results/living_room.acceptance.json) ghi `fail` cho lần chạy không lấy được mục tiêu. Theo ADR-043, khi lập lại báo cáo đúng quy tắc thì phép đo này còn `pending`. Không thể dùng số 0 cũ để tính mức tăng tỷ lệ thành công. [Ứng viên f1214](runbooks/living-room-verification.md) là lần dựng riêng và có số liệu sau.

| Phép đo trên f1214 | Quan sát | Diễn giải |
|---|---|---|
| Lập kế hoạch trên 20 mục tiêu | Chính 14, tư thế thật 15, A* thực thi 16. | A* có tư thế thật. Muốn so về chính sách phải kiểm soát thông tin đầu vào. |
| Dự báo bị chặn | AUROC ngoại tuyến 0,8667. Trong vòng kín 0,2983. Ở ngưỡng 0,5 phát hiện 0/27 lệnh bị chặn cả hai bước. | Một mục tiêu đóng góp 24/27 trường hợp. Bảy lệnh bị chặn một phần được tính riêng. |
| Định vị lại trên 40 góc nhìn | Sai số vị trí trung vị ban đầu 0,1917 m. Sau tìm kiếm, ảnh thật 0,2342 m, ảnh dựng 0,2259 m. | Đối chứng ảnh dựng trượt giới hạn 0,10 m. ADR-048 giữ kết quả vị trí ở trạng thái chờ. |
| Mặt nạ vùng quan sát | 0,15 m² còn trống ở ngưỡng 0,1. C3 B giữ 14,16 m² ở ngưỡng 0,005. | Cả 896 vị trí đã ghi trong nhánh chính đều ngoài vùng lưới 0,1 cho phép. |

### Hai cảnh báo khi diễn giải

[Đánh giá S2 và S3](03-eval-plan.md) trên bộ thử khác cho thấy bộ phát hiện bị chặn còn bỏ sót nhiều trường hợp và phép chấm chỉnh sửa phi lý đạt AUROC 0,573 trên 23 trường hợp hợp lệ, khoảng 0,454-0,684. Chưa đủ cơ sở giao quyền xác nhận hình học cho điểm dự báo này.

Phép đo thứ ba là [bộ R trên bản dựng v3 gốc](results/living_room.observed-edit.json). Bộ này có 24 cặp điểm được chọn có chủ đích và chưa có nhãn vật lý. Nó dùng để tìm phản ví dụ về hình học sau chỉnh sửa. Tuyệt đối giữ riêng ID vật, tọa độ và kết quả của v3 với f1214.

## 7. Phản ví dụ cho cách rút gọn theo tâm ô

### Thiết kế phép phát lại

Phép phát lại dùng dữ liệu riêng của f1214. [Bản tổng hợp](results/living_room.decision-state.json) ghi SHA-256 của báo cáo, manifest cấu hình, chương trình cảnh và tệp Gaussian đã đối chiếu trước khi chạy. Phát lại bốn nhánh trên cùng 20 bộ điểm đầu, đích và hướng đầu. Kiểm tra số bước, quãng đường, khoảng cách cuối, điểm gần nhất và kết quả từng lượt trước khi thay đổi đầu vào.

Mỗi lệnh gồm hai bước ở 12 khung/giây. [Bộ thực thi](../src/world2/sim/actions.py) kiểm tra vị trí cuối của từng bước trên lưới 10 cm đã mở rộng vật cản. Khi lưới từ chối, robot giữ vị trí và vẫn cập nhật góc. Biến cố dương ở đây là **ít nhất một bước bị từ chối**. So sánh cùng một lệnh, cùng hướng, chỉ thay vị trí bắt đầu bằng tâm ô. Mỗi thử nghiệm kế tiếp lại dùng vị trí đã lưu.

| Nhánh | Lệnh | Có từ chối | Bỏ sót khi lấy tâm | Báo chặn nhầm | Xác nhận bằng cả ô |
|---|---:|---:|---:|---:|---:|
| Chính | 438 | 34 | 28 | 4 | 357 |
| Biết tư thế thật | 416 | 7 | 3 | 1 | 381 |
| Ước lượng hướng bằng mô hình | 428 | 56 | 32 | 6 | 305 |
| Bỏ định vị lại | 447 | 57 | 14 | 7 | 327 |
| **Cộng theo lệnh** | **1.729** | **154** | **77** | **18** | **1.370** |

Phép thay tâm bỏ sót **77/154** lệnh có từ chối và báo chặn nhầm **18/1.575** lệnh đi qua. Đây là mô hình rút gọn được dựng để kiểm tra giả thuyết. World2 hiện vẫn tích phân từ vị trí liên tục.

Trong nhánh chính, dịch 1 cm theo một trong bốn hướng trục và vẫn ở cùng ô đủ đảo từ cả hai bước qua thành cả hai bị chặn hoặc ngược lại ở 9 lệnh. Cả 9 thuộc một mục tiêu. Đó là phản ví dụ về mất thông tin khi nén, chưa phải yêu cầu mọi hệ định vị phải chính xác đến 1 cm.

## 8. Khi nào cả ô đủ để ra quyết định?

Với hướng và lệnh cố định, mỗi bước tự do tịnh tiến toàn bộ hình vuông xuất phát. Ở mỗi bước, xét mọi ô giao với hình vuông đã tịnh tiến, kể cả biên. Chỉ xác nhận nếu tất cả đều trong lưới và trống. Quy nạp qua hai bước cho kết luận về hai vị trí cuối. Phép thử không kiểm tra liên tục đường quét giữa chúng.

Giả sử vị trí ban đầu hợp lệ. Nới mỗi phía của ô thêm `e` mét. Khi hướng đầu có thể lệch tối đa α, mỗi độ dời tự do `d_k` tính từ điểm bắt đầu có thể quay theo góc đó. Nới thêm `2 × ||d_k|| × sin(α/2)` theo mỗi trục để bao độ lệch. Các mức dưới đây là **kịch bản giả định**, chưa được hiệu chuẩn từ camera.

| Nới mỗi phía | Xác nhận với hướng đúng | Xác nhận với sai số hướng tới 5° | Chưa rõ khi lệch tới 5° |
|---|---:|---:|---:|
| 0 cm | 1.370 | 1.336 | 393 |
| 2 cm | 1.193 | 1.142 | 587 |
| 5 cm | 967 | 919 | 810 |

Ở mức gốc, cả 1.370 lệnh được xác nhận đều qua theo [quy tắc lưới](results/living_room.decision-state.json). Trong 359 lệnh chưa rõ, 205 qua ở vị trí lưu. Gộp “chưa rõ” vào “có vật cản” sẽ làm mất những trường hợp này.

### Vì sao chưa nên dùng để tăng tốc?

Trong 20 lượt đo xen kẽ sau hai lượt làm nóng trên CPU arm64, Python 3.13.7, trung vị kiểm tra trực tiếp là **4,86 µs/lệnh**. Kiểm tra cả ô rồi tra vị trí chính xác khi cần mất **9,55 µs/lệnh**. Cách thứ hai chậm hơn cả 20 lượt. Hai bên đều đã có sẵn ô, hướng và vị trí.

Nếu có thể tránh hoàn toàn chi phí lấy vị trí ở 1.370 lệnh, điểm hòa vốn minh họa là `(9,55 - 4,86) / (1.370 / 1.729)`, xấp xỉ 5,9 µs mỗi lần tránh được. Khi cùng một tư thế phục vụ nhiều ứng viên, phải đo lại theo **quyết định** và tính cả bộ nhớ đệm.

## 9. Một lệnh bị chặn cho biết điều gì?

Tách [lưới chiếm chỗ](../src/world2/sim/occupancy.py) thành lớp hình học và lớp từ chối do thiếu mật độ quan sát. Mở rộng từng lớp cùng bán kính 0,35 m và kiểm tra hợp của chúng bằng đúng lưới ban đầu tại mọi ô. Với mỗi lệnh, gán nguyên nhân cho **vị trí đầu tiên bị từ chối**. Tiếp tục phát lại bước còn lại để kiểm tra vết thực thi.

| Nhánh f1214 | Chỉ hình học | Chỉ độ phủ | Cả hai | Ngoài lưới |
|---|---:|---:|---:|---:|
| Chính | 33 | 1 | 0 | 0 |
| Biết tư thế thật | 7 | 0 | 0 | 0 |
| Ước lượng hướng bằng mô hình | 56 | 0 | 0 | 0 |
| Bỏ định vị lại | 52 | 5 | 0 | 0 |
| **Tổng lần chặn đầu** | **148** | **6** | **0** | **0** |

[Phân tích mới](results/living_room.decision-state.json) cho thấy hình học chi phối các lần chặn **sau khi lưới đã chọn được đích và đường đi**. Lớp độ phủ còn ảnh hưởng tới những điểm đầu bị loại và những đường chưa bao giờ được thử. Vì vậy 6/154 không đo tầm quan trọng chung của độ phủ.

### Khi đổi câu hỏi, nguyên nhân cũng thay đổi

Trên [bản v3 gốc](runbooks/living-room-verification.md), 5.848 đoạn thẳng có đầu mút hợp lệ trước và sau chỉnh sửa trong cả hai biến thể ngưỡng 0,005. Trong số đó, 693 đoạn chuyển từ khoảng hở liên tục trên 0,40 m xuống dưới 0,30 m theo hộp dựng. Cả 693 đã bị lưới chặn từ trước. Lớp độ phủ tác động một mình ở 372 đoạn, đồng thời với hình học ở 321 đoạn.

Một hướng đối chứng khác là [Splat-Nav](https://arxiv.org/abs/2403.02751), lập kế hoạch trực tiếp trên bản đồ Gaussian. Khi thử phương án đó, vẫn cần tách sai số của bản đồ khỏi khả năng tìm đường trên bản đồ đã cho.

**Hệ quả thiết kế.** Cần giữ riêng bốn mẫu số gồm yêu cầu đến hệ, yêu cầu có đầu mút hợp lệ, ứng viên được xét và lệnh thực sự chạy. Sự khác biệt giữa hai thí nghiệm là lý do để giữ các mẫu số này. Chúng dùng hai bản dựng và hai cách chọn mẫu khác nhau.

## 10. Kiến trúc một vòng quyết định

[Mở sơ đồ kiến trúc ngoại tuyến](diagrams/world2-decision-loop.html). Sơ đồ thể hiện thiết kế đề xuất. Mục tiêu có thể nhập bằng tay. A* và CEM đủ để khởi động thử nghiệm khi chưa có VLM hoặc VLA.

### Ai được phép kết luận điều gì?

Bộ nhận thức cung cấp các giả thuyết về cảnh. Bộ kiểm tra xác định phạm vi có thể đi theo mô hình đang dùng. Bộ dự báo sắp xếp các lựa chọn còn hợp lệ. Bộ thực thi quyết định kết quả thật sự của **lần chạy mô phỏng**. Người đo độc lập là nguồn cho nhãn **phòng thật**.

Giả sử người dùng muốn đi tới phía sau ghế. Một bước có thể được lưới cho phép trong khi khoảng hở thật chưa rõ. Hệ ghi cả hai kết luận, chỉ chạy trong mô phỏng và chỉ ra đoạn sàn cần quan sát. Khi nhận thêm số đo, hệ tạo phiên bản bằng chứng mới rồi đánh giá lại.

> **Đường phản hồi có giới hạn.** Dự báo của JEPA có thể thay đổi thứ tự lệnh. Mô phỏng có thể thay đổi vị trí dự kiến. Chỉ bằng chứng quan sát mới làm thay đổi trạng thái “đã quan sát” của vùng sàn.

## 11. Hợp đồng dữ liệu giữa các thành phần

Bắt đầu bằng một tệp kết quả đi kèm, chỉ đọc từ hiện trạng. Tên `world2.decision/1` dưới đây là đề xuất. Bản ghi mô tả một lần ra quyết định. Trạng thái thế giới vẫn dùng [SceneProgram v1](../src/world2/proxy/program.py). Bản ghi không chứa ảnh, đặc trưng lớn hay bản sao toàn cảnh.

| Nhóm trường đề xuất | Nội dung tối thiểu | Khi thông tin thiếu hoặc cũ |
|---|---|---|
| `source` | ID lần dựng, `program_sha`, băm tệp đầu vào, phép căn chỉnh, băm lưới, cấu hình, chỉnh sửa và bản sau ổn định. | Sai băm hoặc dòng chỉnh sửa thì từ chối đọc và ghi lỗi. |
| `query` | Tác vụ, thực thể, hình dạng thân, hệ trục, mốc thời gian, loại lệnh, chân trời và phiên bản quy tắc. | Hai vật cùng khớp thì yêu cầu xác định lại mục tiêu. |
| `belief` | Miền tư thế khả dĩ, nguồn tỷ lệ, độ tin cậy hình dạng, vết quan sát, dải tham số vật lý và thời điểm cập nhật. | Không biết cận thì lưu `null` cùng lý do. Tuyệt đối tránh tự điền sai số 0. |
| `candidates` | ID và băm chuỗi lệnh có thứ tự, mô hình sinh, hạt giống, kết quả kiểm tra, điểm thành phần và thời hạn. | Loại chuỗi sai đơn vị hoặc quá hạn. Giữ nguyên số lượng bị loại. |
| `verdict` | Kết quả theo lưới, theo khoảng hở, theo thực thi và theo đo thật. Lý do, hành động đã chọn, yêu cầu đo tiếp. | Mâu thuẫn giữa nguồn được lưu rõ, chờ rà soát. |
| `outcome` | Liên kết bản ghi sau hành động, kết quả quan sát, chi phí và sai lệch với dự báo. | Chỉ bổ sung sau thực thi. Tách trường này khỏi đầu vào của bộ chọn lệnh. |

Phải phân biệt `SceneProgram.sha()` dùng kiểm tra dòng chỉnh sửa với SHA-256 trên byte tệp dùng đối chiếu hiện vật. Khóa tra cứu kết quả gồm cả phiên bản lệnh, bản đồ, tư thế và mô hình. Sau một lần dời vật, xóa hiệu lực lưới, ảnh đích và mọi điểm số phụ thuộc. Giữ bản cũ cho phát lại.

## 12. Từ bất định đến một yêu cầu quan sát

Gọi `b_t` là phân bố các trạng thái và tham số còn phù hợp với lịch sử quan sát. Ban đầu có thể dùng tập khoảng giá trị thay cho phân bố. Khoảng sai số có cận, độ lệch chuẩn thực nghiệm và điểm tự tin của mạng có ý nghĩa khác nhau. Chọn một loại và ghi rõ cách suy ra, thời gian hiệu lực và các sai số dùng chung.

### Ví dụ về cùng một lối đi

[Quy trình bộ R](runbooks/living-room-verification.md) dùng hai phép đo khoảng cách nhỏ nhất từ đường tâm đến vật cản dọc toàn đoạn trong chiều cao thân. Cho ngưỡng 0,35 m và giả sử sai số mỗi lần đọc 0,02 m. Các số sau chỉ để minh họa quy tắc. Phải xác minh cả hai đầu đoạn và tỷ lệ trước khi dùng.

| Hai lần đọc giả định | Kiểm tra hai biên | Kết luận cho đường thẳng |
|---|---|---|
| 0,40 và 0,39 m | Cận dưới nhỏ nhất 0,37 m | Đủ khoảng hở theo phép đo |
| 0,31 và 0,32 m | Cận trên lớn nhất 0,34 m | Thiếu khoảng hở |
| 0,36 và 0,37 m | Dải giá trị chạm ngưỡng | Chưa rõ, cần giảm sai số |
| 0,30 và 0,41 m | Hai lần đọc mâu thuẫn | Kiểm tra lại mốc và vật cản |

Với xác suất đã hiệu chuẩn, giá trị kỳ vọng của phép đo `m` có thể tính bằng rủi ro tối ưu hiện tại trừ rủi ro tối ưu kỳ vọng sau đo, rồi trừ chi phí đo quy về cùng đơn vị. Chỉ đo khi lợi ích ròng dương hoặc quy tắc bắt buộc phải xác minh. Khi chưa có phân bố, báo số kết luận có thể đổi và chi phí riêng.

Nếu tỷ lệ toàn phòng sai, đo thêm cùng một khe cửa từ cùng mốc không loại được sai lệch hệ thống. Ưu tiên chuẩn hóa mốc trước. Khi chỉ một mép vật bị che, bổ sung góc nhìn vào mép đó. Nếu mọi giá trị còn phù hợp đều dẫn tới cùng lựa chọn, bỏ qua phép đo thừa.

## 13. Từ chỉnh sửa cảnh đến kiểm định nhân quả

Đặt câu hỏi hẹp cho mỗi cặp điểm `i`. Khi giữ nguyên hình dạng thân, hai đầu đoạn và phiên bản quan sát, việc dời vật có làm đường thẳng chuyển từ đủ sang thiếu khoảng hở sau khi các vật ổn định? Gọi kết quả ở hai trạng thái là `Y_i(0)` và `Y_i(1)`. Chỉ lấy hiệu khi cả hai đều có nhãn cùng định nghĩa.

| Can thiệp | Giữ cố định | Biến cần đo |
|---|---|---|
| Đổi nhãn hoặc màu | Tư thế, hình dạng, ID và khung tọa độ | Độ ổn định của kiểm tra hình học và biến động thứ hạng JEPA |
| Dời vật bằng tệp chỉnh sửa | Cảnh cha, đầu mút, cách tính khoảng hở và cấu hình ổn định | Vị trí thực sau ổn định, thay đổi khoảng hở, vật khác bị ảnh hưởng |
| Tác động lực trong MuJoCo | Tư thế xuất phát, tham số và thời lượng từng đối chứng | Phân bố độ dời, xoay và tiếp xúc theo các giả định vật lý |
| Đổi ngưỡng độ phủ | Cùng cảnh và cùng tọa độ gốc | Số đầu mút bị loại, số kết luận đổi trên phần chung |

[Chỉnh sửa vị trí](../src/world2/proxy/edit.py) cho biết điều gì xảy ra nếu vật đã được đặt ở đó. [Tác động lực](../src/world2/sim/actions.py) còn phụ thuộc khối lượng, ma sát và tiếp xúc. Cả hai cùng cho ra hình ảnh chiếc ghế đã dịch chuyển nhưng trả lời hai câu hỏi khác nhau. Trên v3, vật 20 gần như đứng yên sau khi đặt, trong khi vật 51 rơi 1,489 m. Phải kiểm tra cả diễn biến nền bằng nhánh không chỉnh sửa với cùng thời gian ổn định.

[Causal Confusion in Imitation Learning](https://proceedings.neurips.cc/paper/2019/hash/947018640bf36a2bb609d3557a285329-Abstract.html) nêu rủi ro học tín hiệu tương quan với hành động. Ở World2, kết quả can thiệp chỉ có hiệu lực trong mô hình đã dùng. Cần đối chiếu cả hai trạng thái với phòng thật trước khi kết luận tác động ngoài mô phỏng.

## 14. Cách tích hợp VLM, VLA và JEPA

### Ngôn ngữ chỉ định mục tiêu

Đầu tiên cho người dùng chọn vật, điểm đích và hệ trục trực tiếp. Sau đó thử VLM chuyển câu “đi tới khoảng trống sau ghế cạnh bàn” thành tập ID ghế, ID bàn, quan hệ, hướng nhìn quy chiếu và điều kiện dừng. Bộ kiểm tra đối chiếu mọi ID với phiên bản cảnh. Khi “sau” có hai cách hiểu, hệ yêu cầu phân biệt theo camera hay theo trục của ghế. Đo riêng lỗi chọn vật, lỗi quan hệ và lỗi thực thi.

### Chính sách đề xuất chuỗi lệnh

[Đế vi sai của World2](../src/world2/sim/robots.py) nhận `Drive(v, w, duration)` với hai thành phần chuẩn hóa trong [-1, 1], vận tốc cực đại 0,8 m/s và 1,8 rad/s. Một lệnh hai khung ở 12 Hz kéo dài 1/6 giây mô phỏng. Đây là nhịp quyết định danh định 6 Hz. Đo độ trễ thực trên máy riêng. Không có phép đổi mặc định từ hành động tay gắp bảy chiều sang cặp vận tốc này.

Nếu thử VLA, dùng dữ liệu phù hợp với đế, lưu loại robot, hệ trục, thời hạn và bước lấy mẫu. So với bộ sinh chuỗi đơn giản cùng số ứng viên. Lệnh quá hạn hoặc sai miền bị loại có lý do. Chỉ thực thi phần đầu, cập nhật quan sát rồi lập kế hoạch lại.

### Dự báo xếp hạng

[Cấu hình hiện tại](../configs/jepa_plan_eval.yaml) dùng phương pháp entropy chéo (CEM) để tìm chuỗi lệnh. Mỗi vòng lấy mẫu 96 chuỗi, giữ 8 chuỗi tốt, lặp 4 vòng với chân trời 6 lệnh. Điểm hiện có phối hợp khoảng cách ẩn, tư thế, hướng, va chạm dự đoán và xác suất bị chặn. Điểm phạt mềm vẫn có thể bị một thành phần khác bù trừ.

Trên f1214, [bộ lập kế hoạch lai](../src/world2/eval/planning_eval.py) còn dùng điểm đích trung gian nhìn trước 0,9 m dọc đường A*. Lưới tính chi phí có thêm biên 0,10 m so với lưới thực thi. Nếu không còn đường trên lưới có thêm biên, hệ dùng đường gốc. Vì vậy so hai tỷ lệ đến đích chưa thể cô lập đóng góp của JEPA.

Đề xuất thử riêng bộ lọc ràng buộc trước khi xếp hạng. Ghi danh sách bị loại, lý do, điểm hình học và phần thay đổi do JEPA. Nếu tập trống, yêu cầu thêm thông tin hoặc thử lập lại đường. Giữ bộ thực thi hiện hành làm chốt kiểm tra cuối. Đánh giá ảnh hưởng của độ trễ bằng thời gian từ quan sát tới lệnh, kể cả khi bỏ qua một nhịp.

## 15. Bốn giả thuyết và cách bác bỏ

| Giả thuyết | Thí nghiệm đối chứng | Bằng chứng khiến nhóm thu hẹp hoặc dừng |
|---|---|---|
| H1. Trạng thái rút gọn giảm chi phí ở cùng chất lượng quyết định. | So vị trí liên tục, tâm ô, bao cả ô và truy vấn lại khi chưa rõ. Tính cả lấy tư thế, dùng lại và ghi nhật ký. | Sai thêm trên tập giữ riêng hoặc thời gian và số phép đo đều không giảm. |
| H2. Nguồn bằng chứng giúp chọn phép đo hữu ích. | Cùng ngân sách, chọn vùng có thể đổi quyết định, vùng thưa nhất hoặc ngẫu nhiên. Chấm bằng nhãn để riêng. | Chỉ giảm số lần từ chối nhờ công nhận sai lối đi hoặc không hơn quy tắc đơn giản. |
| H3. JEPA giúp chọn chuỗi tốt hơn sau chỉnh sửa. | Cố định ứng viên. So điểm hình học, thêm điểm ẩn, tráo điểm ẩn trong cùng quyết định và bỏ nhánh dự báo bị chặn. | Hiệu ứng biến mất khi ghép cùng tư thế, hoặc tráo điểm vẫn cho kết quả tương đương. |
| H4. Cấu trúc giảm nhu cầu dữ liệu. | Học trên các tập quỹ đạo lồng nhau, giữ nguyên bộ mã hóa, cách chia cảnh, ngân sách tinh chỉnh và phép chấm. | Cần số quỹ đạo tương tự để đạt cùng mức chất lượng, hoặc lợi thế chỉ thấy trên cảnh đã học. |

### Tách khả năng đề xuất khỏi khả năng chọn

Trong thử nghiệm cố định, sinh trước danh sách ứng viên độc lập với bộ chấm và lưu thứ tự. Phát lại từng ứng viên từ cùng ảnh chụp trạng thái mô phỏng. Chi phí tham chiếu phải đo được từ kết quả chạy, ví dụ quãng còn lại đến đích kèm số bước bị từ chối. Lưu riêng từng thành phần và định trước cách ưu tiên. Đánh giá khoảng cách tới lựa chọn tốt nhất có sẵn trong danh sách.

Trong thử nghiệm vòng kín, CEM thay đổi mẫu theo điểm nên hai bộ chấm sẽ tạo các chuỗi khác nhau dù cùng hạt giống. So toàn hệ trên cùng mục tiêu và cùng ngân sách. Ghi cả kết quả tốt nhất có trong tập ứng viên để nhận ra trường hợp bộ sinh thiếu phương án tốt.

## 16. Phép đo, thống kê và giới hạn suy rộng

Theo nguyên tắc [phân loại có thể từ chối](https://arxiv.org/abs/1705.08500), đọc rủi ro cùng tỷ lệ được trả lời. Hệ luôn trả lời “chưa rõ” tránh được nhiều sai lầm nhưng không giúp người dùng chọn đường. Phân biệt tỷ lệ được trả lời với mật độ quan sát dùng để tạo bản đồ.

| Đại lượng | Tử số và mẫu số | Cách đọc |
|---|---|---|
| Tỷ lệ có câu trả lời | Số kết luận thông hoặc chặn chia cho mọi truy vấn hợp lệ ban đầu. | Ghi riêng đầu mút bị loại, lỗi hệ thống và chưa rõ. |
| Rủi ro khi báo thông | Số báo thông nhưng đo thấy chặn chia cho số báo thông có nhãn xác định. | Kèm số báo thông thiếu nhãn để thấy thiên lệch xác minh. |
| Bỏ sót vật cản | Số báo thông sai chia cho mọi đoạn đã đo là chặn. | Báo thêm số chưa rõ trong nhóm này. |
| Từ chối nhầm lối thông | Số báo chặn trên những đoạn đã đo là thông chia cho số đoạn đã đo là thông. | Tách quyết định chặn với yêu cầu đo thêm. |
| Kết quả hành trình | Số đến đích trong ngân sách trên số lượt bắt đầu. Báo thêm số bắt đầu trên số yêu cầu. | Báo theo nhóm đường, mức che khuất và bản chỉnh sửa. |
| Chi phí | Số lần suy luận, số đo mới, độ trễ trung vị và phân vị 95, giờ GPU, bộ nhớ đỉnh. | Đo trên cùng thiết bị, tải và chính sách lưu đệm. |

Mẫu số bằng 0 được ghi là chưa đo được. So cặp theo cùng mục tiêu, giữ toàn bộ bước của một lượt khi lấy mẫu lại. Nêu số cặp mỗi bên thắng và khoảng bất định. Khi có nhiều phòng, tách theo phòng trước, rồi mới theo mục tiêu. Các lệnh nối tiếp và các nhánh dùng cùng điểm đầu có tương quan.

**Giới hạn kết luận.** Một phòng và một bộ hành lang chọn theo bất đồng chỉ đủ tìm lỗi. Để ước lượng hiệu quả ngoài phân phối cần mục tiêu, vật, bản chỉnh sửa và phòng giữ riêng. Lợi ích trên quỹ đạo mô phỏng không chứng minh giảm số giờ điều khiển từ xa của con người. [Roadmap triển khai](09-world-state-roadmap.md) quy định cách mở rộng từng bước.

## 17. Một phản ví dụ có thể chạy không cần dữ liệu riêng

Xét bài toán một chiều ở biên của lưới đã mở rộng vật cản. Tọa độ từ 0 tới dưới 100 mm nằm trong cùng ô trống. Từ 100 mm trở đi bị từ chối. Lệnh đi thẳng với vận tốc 72 mm/s trong hai khung ở 12 Hz. Mỗi khung đi được 6 mm. Nếu bị từ chối, giữ vị trí và thử tiếp ở khung sau.

```python
def accepted_steps(start_mm: int) -> int:
    x = start_mm
    count = 0
    for _ in range(2):
        if x + 6 < 100:
            x += 6
            count += 1
    return count

assert accepted_steps(50) == 2
assert accepted_steps(86) == 2
assert accepted_steps(96) == 0
assert [sum(accepted_steps(x) == k for x in range(100))
        for k in (0, 1, 2)] == [6, 6, 88]
```

Hai vị trí 86 và 96 mm chỉ cách nhau 1 cm. Điểm đầu đi lần lượt tới 92 và 98 mm. Điểm sau thử tới 102 mm hai lần và bị từ chối cả hai. Tâm ô 50 mm luôn cho câu trả lời đi được hai bước. Với mọi vị trí nguyên trong ô, 88 điểm đi được cả hai bước, 6 điểm chỉ đi được một và 6 điểm bị chặn hoàn toàn.

**Thông tin cần thêm nhỏ đến mức nào?** Cho đúng một lệnh trên, chỉ cần biết `x < 88 mm` để xác nhận đi trọn hai bước. Muốn phân biệt chặn một và hai lần, cần thêm mốc 94 mm. Khi thay vận tốc, đổi hướng hoặc kéo dài chân trời, các mốc cũng đổi.

Ví dụ này chứng minh có thể giảm thông tin theo câu hỏi cụ thể. Nó cũng chỉ ra giới hạn của một mã trạng thái cố định. Các số 6, 6 và 88 là kết quả liệt kê các tọa độ nguyên trong ví dụ, không phải tần suất đo từ f1214.

## 18. Từ lối đi đến chiếc ly

Một lớp biểu diễn chung cần cho phép giữ các biến khác nhau theo nhiệm vụ. Câu hỏi về chiếc ly cho thấy nơi giả thuyết mất hiệu lực nếu áp nguyên bộ trường của robot di động cho thao tác tiếp xúc.

| Câu hỏi | Thông tin có thể đủ bước đầu | Khi nào phải tăng chi tiết? |
|---|---|---|
| Ly nào ở bên phải bình? | ID, vị trí tương đối, góc nhìn và độ chắc chắn của nhận dạng. | Có nhiều ly gần nhau hoặc khung “bên phải” chưa rõ. |
| Bàn tay có đi tới quai được không? | Vùng tiếp cận, hình dạng quai, kích thước tay, khoảng hở và giới hạn khớp. | Hộp bao kín lỗ quai hoặc mép ly bị che. Cần hình học cục bộ. |
| Nâng ly có trượt không? | Miền khối lượng, tâm khối, điều kiện tiếp xúc và giới hạn phản hồi. | Bề mặt ướt hoặc lượng nước chưa biết. Cần quan sát tương tác như lực và trượt. |
| Khi di chuyển, nước có tràn không? | Mức chất lỏng, hướng trọng lực và quỹ đạo dự kiến. | Gia tốc và dao động mặt nước làm mô hình vật rắn thuần túy mất hiệu lực. |

Bản thảo [ViTacPhys](https://arxiv.org/abs/2608.21355) dùng quan sát thị giác và xúc giác để ước lượng lớp khối lượng, lớp ma sát và độ cứng. Đó là một hướng nghiên cứu cho biến ẩn. Một mô hình nhận biết “ly thủy tinh” từ ảnh chưa có cơ sở gán chính xác hệ số ma sát tức thời.

**Điều có thể dùng chung** là danh tính vật, tọa độ, thời gian, nguồn, bất định, điều kiện hợp lệ và cách kiểm tra kết quả sau can thiệp. Hàm chuyển trạng thái, cảm biến và nhịp điều khiển phụ thuộc nhiệm vụ. Lợi ích của World2 là có thể kiểm chứng phần dùng chung bằng một căn phòng trước khi quyết định có nên đầu tư vào tác vụ tiếp xúc.

Nghiên cứu này dừng ở thiết kế và thử nghiệm mô phỏng. [Lộ trình triển khai](09-world-state-roadmap.md) giữ điều khiển phần cứng ngoài phạm vi phát hành World2.
