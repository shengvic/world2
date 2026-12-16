# Từ video điện thoại đến mô phỏng một căn phòng với World2

- **Status** Nghiên cứu trước thiết kế, bản 1.0. Mốc mã nguồn `main` tại `1f834eb`. Các đề xuất đang chờ kiểm chứng.
- **Last updated** 2026-12-14
- **Related** [Mục tiêu sản phẩm](05-prd.md), [kiến trúc](01-architecture.md), [kết quả đo](03-eval-plan.md), [kiểm tra tái tạo](06-reconstruction-review.md), [các quyết định ADR](../memory/DECISIONS.md).

## 1. World2 cần chứng minh điều gì?

**Dời chiếc ghế sang bên có mở được lối qua cửa cho robot không?** World2 cần cho người dùng xem lại đúng căn phòng, di chuyển đúng chiếc ghế, mô phỏng nơi nó đứng lại và chỉ ra đoạn đường nào đã có đủ bằng chứng. Có lúc câu trả lời hữu ích nhất là đề nghị quay thêm phía sau ghế.

Mục tiêu của [World2](../README.md) là tạo một thế giới 3D có trạng thái lưu được, sửa được và dùng lại được từ ảnh hoặc video của một địa điểm. Nghiên cứu này xét video nhiều góc nhìn, một tầng, đồ vật cứng và robot di chuyển trên sàn. Ảnh đơn, tuyến ngoài trời dài và robot leo bậc cần bộ kiểm chứng riêng.

> **Giữ COLMAP, 3D Gaussian Splatting (3DGS), mô hình vật thể và MuJoCo làm mốc so sánh.** Ưu tiên kiểm tra kích thước, điểm tựa và khoảng hở sau chỉnh sửa. Khi đã xác nhận được hình học cho tác vụ đó, mới đánh giá lợi ích của mô hình dự báo JEPA.

| Câu hỏi của người dùng | Bằng chứng tốt nhất hiện có | Quyết định nghiên cứu |
|---|---|---|
| Có thể nhìn quanh phòng? | Một lần quay điện thoại dựng được 565/610 khung. Chất lượng thay đổi giữa hai đoạn phim. | Khả thi gần đường đã quay. Đo thêm ở một lộ trình được giữ riêng. |
| Dời vật xong, vật có đứng vững? | Có vật dịch 1,489 m khi mô phỏng ổn định. Một cách sửa làm vật lệch khỏi ảnh. | Kiểm tra theo từng vật, cả hình ảnh và điểm tựa. |
| Còn lối đi qua cửa? | Sau khi dời ghế, cả 10 lượt mô phỏng tới đích trên lưới 5 cm. Hai lượt hụt khoảng hở thử nghiệm. | Đo cửa thật, kiểm tra cùng cặp điểm trước và sau khi dời vật. Xem phép thử tổng hợp ở mục 8. |

**Đã đủ căn cứ để thiết kế phép đo và chọn đối chứng.** Chưa đủ để cam kết độ chính xác theo mét, tự động mở vùng thiếu quan sát, hay xác nhận hành vi robot thật. Nghiên cứu này giữ nguyên các tiêu chí nghiệm thu của dự án.

Mục 2-5 giải thích cơ chế và sai số. Mục 6-11 kiểm tra vật thể, cửa và đường đi. Mục 12-17 xác định cách kiểm chứng, chi phí và điều kiện chuyển giai đoạn. Số liệu bên dưới phân biệt báo cáo đã lưu, thí nghiệm CPU, công bố bên ngoài và đề xuất.

## 2. Từ nhiều ảnh 2D đến một thế giới có trạng thái

### Hình học đến từ chuyển động của camera

Một điểm ảnh chỉ xác định một tia nhìn. Khi camera đổi vị trí và cùng một chi tiết xuất hiện ở nhiều ảnh, [COLMAP](https://colmap.github.io/tutorial.html) ước lượng tư thế camera, tam giác hóa điểm 3D và tối ưu đồng thời các điểm lẫn camera để giảm sai số chiếu lại. Xoay máy tại chỗ cho ít thông tin về chiều sâu. Ảnh nhòe, thiếu hoa văn, vật đang di chuyển và họa tiết lặp đều làm việc ghép điểm khó hơn.

Trong cặp ảnh đã chỉnh thẳng hàng, chiều sâu gần bằng `Z = fB/d`, với tiêu cự `f` và độ lệch ảnh `d` tính bằng pixel, khoảng cách giữa hai tâm camera `B` tính bằng mét. Khi sai số pixel cố định, độ nhạy theo độ lệch ảnh tăng theo `Z²/(fB)`. Do đó nên chọn khung vừa đủ chồng lấn, vừa có dịch chuyển ngang nhìn thấy được.

### Mỗi dạng dữ liệu trả lời một câu hỏi

| Lớp | World2 làm gì? | Cần kiểm tra độc lập |
|---|---|---|
| Hình ảnh | [3DGS](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) học vị trí, kích thước, hướng, độ đục và màu theo góc nhìn của mỗi Gaussian. Bộ dựng ảnh trộn các đóng góp từ gần đến xa trên tia. | Camera mới có thấy đúng màu và vùng vừa lộ ra? |
| Hình học | [SAM 2](https://arxiv.org/abs/2408.00714) tách vật trên ảnh. [Bước gán điểm](../src/world2/proxy/lift.py) nối mặt nạ 2D với các Gaussian. Một hộp có hướng xấp xỉ mỗi vật. | Biên, kích thước, khoảng hở và điểm nào thực sự thuộc vật? |
| Trạng thái và vật lý | [SceneProgram](../src/world2/proxy/program.py) lưu ID, tư thế, kích thước, thuộc tính và khả năng di chuyển. MuJoCo cập nhật trạng thái. | Vật có điểm tựa, có xuyên nhau, có dịch đúng khi tương tác? |
| Đường đi và dự báo | [Lưới chiếm chỗ](../src/world2/sim/occupancy.py) giới hạn đường đi. JEPA học từ các chuỗi mô phỏng của chính cảnh. | Đâu là vùng đã thấy? Dự báo có giúp hoàn thành tác vụ? |

**Các lớp phải dùng chung hệ quy chiếu.** Duy trì hệ camera OpenCV, thế giới trục z hướng lên, quaternion thứ tự `wxyz` và ID vật thể ổn định theo [kiến trúc](01-architecture.md). Khi dời ghế, mọi lớp phải dùng cùng phiên bản tư thế. Bề mặt sau ghế chưa từng xuất hiện vẫn phải được đánh dấu chưa biết.

## 3. Những công trình nào thực sự so sánh được?

Các công bố dưới đây được chọn theo ba câu hỏi. Hệ thống nhận cảm biến gì, biểu diễn va chạm bằng gì và dùng phép thử nào để nối kết quả mô phỏng với thực tế? Sự khác biệt về đầu vào quyết định phần nào World2 có thể áp dụng.

| Nguồn gốc | Kết quả hoặc phương pháp liên quan | Hệ quả cho World2 |
|---|---|---|
| [Mundo](https://mundo-world-model.github.io/) | Tách mô hình 3D, chương trình cảnh, mô phỏng và sinh video theo trạng thái. | Giữ trạng thái tường minh. World2 có thể kiểm tra lại từng ID và tư thế trên ảnh do chính 3DGS dựng. |
| [NVIDIA NuRec, camera đơn](https://docs.nvidia.com/nurec/robotics/neural_reconstruction_mono.html) | Hướng dẫn nêu cảnh tái tạo chỉ có hình ảnh, cần thêm mặt đất để robot đứng. | Hỗ trợ tách hình ảnh và va chạm. Kết luận chỉ áp dụng cho quy trình này. Một mặt phẳng chưa mô tả cửa hay bàn. |
| [EmbodiedSplat, ICCV 2025](https://gchhablani.github.io/embodied-splat/) | Dùng RGB, độ sâu và tư thế từ iPhone, ràng buộc độ sâu và pháp tuyến khi học Gaussian, trích lưới cho Habitat-Sim. | Đối chứng gần nhất về điều hướng. Phải tách riêng lợi ích từ cảm biến sâu khi so với video RGB. |
| [Splat-Nav](https://arxiv.org/abs/2403.02751) | Xây hành lang lập quỹ đạo trên bản đồ Gaussian, kết hợp định vị bằng ảnh. | Có thể lập đường trực tiếp trên biểu diễn này. Bảo đảm với bản đồ vẫn phụ thuộc việc bản đồ chứa đủ vật cản thực. |
| [SIMPLER](https://arxiv.org/abs/2405.05941) và [YUBI-Real2Sim](https://arxiv.org/abs/2610.17521) | So sánh hành vi hoặc thứ hạng chính sách giữa mô phỏng và robot thật. Bản thảo YUBI ghi nhận thứ hạng trùng ở 8/9 so sánh cảnh và tác vụ. | Mượn cách đánh giá theo cặp. Kết quả trên tay máy, camera và tập nhiệm vụ khác không dự báo tỷ lệ thành công của World2. |

Một [nghiên cứu đối chứng năm 2026](https://arxiv.org/abs/2610.00731) ghi nhận tương quan điểm mô phỏng và thực tăng từ 0,51 lên 0,90 trên 10 cặp chính sách và tác vụ tại một trạm hai tay máy. Tỷ lệ, hình học, ảnh và vật lý cùng thay đổi. Từng đóng góp vẫn cần thí nghiệm riêng.

**Cần so sánh từng thay đổi trên cùng cảnh, cùng vật và cùng tác vụ.** Dùng độ đúng của quyết định sau chỉnh sửa làm kết quả cuối. Điểm ảnh, độ sâu và tiếp xúc là các phép đo để giải thích nguyên nhân.

## 4. Ảnh đẹp cho biết gì về chiều sâu?

### Đã đo trên video điện thoại

[Đợt quay thứ tư](runbooks/phone-capture.md) đăng ký được 565/610 khung từ hai đoạn phim, có 61 405 điểm thưa và sai số chiếu lại trung bình 0,638 pixel. [Báo cáo đã lưu](results/living_room.md) đạt PSNR 27,63 dB và SSIM 0,9298 trên tám ảnh, đều từ đoạn thứ nhất. [Cách chia dữ liệu](../src/world2/recon/dataset.py) giữ lại mỗi ảnh thứ tám sau khi ước lượng camera. Các ảnh này đã góp phần xác định tư thế và cấu trúc thưa.

[Phát lại bằng CPU](06-reconstruction-review.md) trên 71 ảnh cho thấy hai vấn đề tách biệt. PSNR đo mức khớp ảnh, giá trị cao hơn là tốt hơn. Sai lệch độ sâu tính theo trục z của camera, giá trị thấp hơn là tốt hơn.

| Phép so sánh ghép cặp | Cách hiện tại | Biến thể thử | Giới hạn diễn giải |
|---|---:|---:|---|
| PSNR sau căn chỉnh toàn cảnh | 23,18 dB | 26,25 dB | Đổi cơ sở màu, 68/71 ảnh tốt hơn. |
| Trung vị chênh độ sâu với điểm thưa | 11,3 cm | 3,0 cm | Hai bên dùng chung camera và dữ liệu. |
| Phân vị 90 của độ lệch | 73,0 cm | 21,5 cm | Vẫn còn những lệch lớn. |
| SimRoom, số góc nhìn có trung vị dưới 2 cm | 8/20 | 6/20 | Khi đổi mức làm mượt từ 0,3 sang 0,05, cả hai đạt 20/20. |

### Hai kết luận có mức chắc chắn khác nhau

**Có thể khôi phục màu bằng phép đổi cơ sở.** [Phép đổi tọa độ](../src/world2/recon/gaussians.py) xoay tâm và hướng của Gaussian nhưng giữ hệ số màu theo hướng nhìn. Đọc hệ số trong hệ cũ bằng phép quay nghịch đảo đã khôi phục điểm tám ảnh đầu trong phạm vi 0,003 dB so với kết quả trước căn chỉnh. Cần kiểm tra bất biến trên [bộ dựng GPU](../src/world2/render/backend.py) khi xoay đồng thời camera và cảnh. Chỉ chuyển cơ sở một lần.

**Kết quả về chiều sâu còn phụ thuộc dữ liệu.** [Độ sâu kỳ vọng](https://docs.gsplat.studio/main/apis/rasterization.html) có thể rơi vào khoảng trống giữa hai bề mặt. Thử lấy độ sâu đầu tiên nơi độ đục tích lũy đạt 50% trên 60 898 quan sát của 26 944 điểm. Chỉ giữ điểm xuất hiện từ ba ảnh, góc tia lớn nhất từ 3°, sai số tối đa 1 pixel, độ đục cuối từ 95%. Kết quả [SimRoom](../configs/validation/synthetic-dense.yaml) cho thấy cần kiểm chứng bằng độ sâu độc lập trước khi đổi định nghĩa.

## 5. Khôi phục kích thước thật bằng cách nào?

### Phân biệt sai tỷ lệ, trôi quỹ đạo và đổi tư thế cầm máy

Nhân đồng thời tọa độ các điểm và khoảng dịch camera với cùng hệ số dương vẫn cho cùng hình chiếu. World2 [căn tỷ lệ](../src/world2/proxy/metric_scale.py) bằng tỷ số giữa độ cao đặt trước và trung vị độ cao camera so với mặt sàn đã khớp. [Cảnh điện thoại](../configs/scene/living_room.yaml) dùng 1,40 m trên [120 camera được chọn cách đều](../configs/proxy.yaml) từ 565 khung đã đăng ký. Một sai lệch 10 cm trong giá trị đặt trước làm kích thước thay đổi khoảng 7,1% nếu giữ nguyên mặt sàn.

Trên CPU, hai nhóm 69 và 51 camera có độ cao trung vị 1,3631 m và 1,4261 m trong hệ đã căn. Ép từng đoạn về 1,40 m sẽ biến cùng một đoạn dài 2 m thành khoảng 2,054 m và 1,963 m, lệch nhau 9,1 cm. Đây là hệ quả của phép chuẩn hóa giả định. Nếu dùng đủ 565 khung, mức lệch là 8,5 cm. Cả hai là phép thử độ nhạy, chưa đo được trôi quỹ đạo.

| Đối chứng đề xuất | Dữ liệu dùng để căn chỉnh | Dữ liệu giữ riêng để kiểm tra |
|---|---|---|
| A. Mốc hiện tại | Chiều cao máy đã ghi, toàn cảnh hoặc một đoạn chỉ định trước. | Bề rộng cửa, khoảng cách giữa hai vật cố định và chênh cao. |
| B. Một chiều dài thật | Một đoạn chuẩn nhìn được từ nhiều góc. Chỉ ước lượng một hệ số chung. | Các kích thước như A, đo ở đầu, giữa và cuối đường quay. |
| C. Camera và quán tính | Ảnh và IMU đồng bộ, ước lượng cả trọng lực và độ lệch cảm biến. | Cùng các mốc như A và B. So sánh cả sai lệch khi quay về điểm xuất phát. |

**Nên thử phương án B trước.** Ghi kích thước trước và sau căn tỷ lệ. Không dùng lại đoạn chuẩn để tính điểm. Nếu sai số tăng theo vị trí dù mốc đầu đúng, kiểm tra ghép ảnh, mặt sàn, biến dạng ống kính và tính liên tục giữa đoạn. Chỉ thử sửa theo đoạn khi có quan sát chung ở vùng nối và mốc độc lập cho thấy trôi.

Với phương án C, [nghiên cứu khởi tạo quán tính](https://arxiv.org/abs/2103.03389) và [hướng dẫn hiệu chuẩn OpenVINS](https://docs.openvins.com/gs-calibration.html) cho thấy cần biết quan hệ camera với IMU, sai lệch thời gian và chuyển động đủ để ước lượng tỷ lệ. Tích phân riêng gia tốc thẳng đứng sẽ tích lũy sai số. Kích thước cửa hay bậc điển hình chỉ là giả định yếu.

## 6. Đúng hình trên ảnh, đúng vị trí khi đặt xuống

[Trình biên dịch MuJoCo](../src/world2/proxy/compile_mjcf.py) hiện tạo hình hộp từ kích thước bao của từng vật. [Bước tinh chỉnh](../src/world2/proxy/refine.py) cải thiện độ giao trên hợp (IoU) giữa hình chiếu hộp và mặt nạ ảnh. Chiều sâu của hộp hoặc diện tích tiếp xúc vẫn có thể sai, nhất là khi chỉ quan sát vật từ một phía.

### Cùng 69 vật trong một căn phòng

[Thí nghiệm CPU](06-reconstruction-review.md) dùng cùng 120 góc có mặt nạ. Trong 14 419 tâm Gaussian đã gán vật và có độ đục trên 0,3, cột “Tâm lệch” cho biết tỷ lệ nằm ngoài hộp tương ứng hơn 10 cm. IoU được tính lại sau khi đặt vật lên điểm tựa. Thể tích là tổng các hộp, tính cả phần chồng nhau.

| Cách khớp hộp | IoU trung vị | Tâm lệch | Thể tích | Vật động | Dịch lớn nhất sau 2 giây |
|---|---:|---:|---:|---:|---:|
| Bỏ tinh chỉnh | 0,291 | 23,2% | 37,1 m³ | 10 | 13,4 cm |
| Theo mặt nạ hiện tại | 0,508 | 54,5% | 36,8 m³ | 10 | 148,9 cm |
| Thêm phạt tâm ở xa | 0,520 | 25,0% | 44,0 m³ | 4 | 1,7 cm |
| Thêm cả phạt đổi thể tích | 0,506 | 27,3% | 35,4 m³ | 6 | 16,0 cm |

Phạt khoảng cách có thể làm hộp nở ra và biến một số vật thành tĩnh. Khi danh sách vật động đổi, mức dịch chuyển nhỏ hơn chưa đủ để xác nhận cách khớp tốt hơn.

### Hai phản ví dụ quyết định cách đo

Với **vật 51**, [phép xét điểm tựa](../src/world2/proxy/objects.py) cho độ chồng 57,7% với vật 24 khi bỏ qua hướng quay. Dùng dấu chân đã xoay chỉ còn 7,3%. Vật rơi rồi dừng. Kiểm tra hình chiếu trọng tâm trong bao lồi các vùng tiếp xúc đã phát hiện cả 4/19 vật động dịch trên 5 cm ở hai phòng. Đây là kiểm tra hồi cứu với hộp đồng chất và mặt đỡ ngang.

Dịch trước **vật 25** đi 13,3 cm và vật 51 đi 4,2 cm làm độ dịch tiếp theo giảm còn 0,066 mm, nhưng IoU riêng của vật 25 giảm từ 0,709 xuống 0,342. Cần giữ nguyên ID và tính cả dịch chuyển do thuật toán sửa. Nếu không đồng thời giữ được mặt nạ, kích thước và điểm tựa, đánh dấu vật cần kiểm tra.

## 7. Cùng một khung cửa, hai cách làm mất lối đi

### Va chạm trong MuJoCo

MuJoCo 3.17.0 trên CPU. Cửa lọt lòng 90 × 200 cm, trụ rộng 10 cm, đà ngang dày 10 cm, chiều sâu khung 12 cm. Quét tâm cầu bán kính 30 cm qua khung ở 101 vị trí cách nhau 1 cm, từ y = -50 đến +50 cm. Đếm vị trí có tiếp xúc sau `mj_forward`. Khung tĩnh, mỗi vị trí được đánh giá riêng.

| Biểu diễn cùng khung cửa | Chính giữa, cao 50 cm | Lệch ngang 22 cm | Chính giữa, cao 185 cm |
|---|---:|---:|---:|
| Một lưới kín 44 tam giác | 71/101 | 71/101 | 71/101 |
| Hai trụ và một đà bằng hộp | 0/101 | 51/101 | 63/101 |

[MuJoCo](https://mujoco.readthedocs.io/en/latest/computation/index.html#convex-decomposition) dùng bao lồi cho va chạm mesh thông thường. Bao lồi phủ cả ô cửa. Ba hộp giữ được lối giữa và vẫn phát hiện chạm trụ hoặc đà. Đây là phép thử riêng trên dạng hình học có thể dùng trong tương lai. World2 hiện xuất hộp.

### Đường đi trên lưới World2

Hành lang 1,6 × 3,2 m. Dịch đồng thời cửa và hai đầu đường đi từ 0 đến 9 cm theo phương ngang, mỗi lần 1 cm. Chiếu mọi vật xuống sàn làm đà ngang chặn cả 10/10 lần ở cửa 90 cm. Bảng đếm số lần A* tìm được đường khi bỏ khối tĩnh nằm hẳn trên thân cao 40 cm.

| Khẩu độ, rộng × cao | Ô 10 cm, giãn 40 cm | Ô 5 cm, giãn 35 cm | Ô 5 cm, giãn 40 cm | Ô 2,5 cm, giãn 40 cm |
|---|---:|---:|---:|---:|
| 65 × 200 cm | 0 | 0 | 0 | 0 |
| 85 × 200 cm | 0 | 10 | 1 | 10 |
| 90 × 200 cm | 1 | 10 | 10 | 10 |
| 95 × 200 cm | 5 | 10 | 10 | 10 |
| 110 × 25 cm | 0 | 0 | 0 | 0 |

[Phép giãn](../src/world2/sim/occupancy.py) làm tròn lên số ô. Yêu cầu 35 cm thành 40 cm theo trục trên lưới 10 cm. Ở cửa 90 cm, cùng giãn 40 cm vẫn có khác biệt giữa hai lưới. Ở cửa 85 cm, chỉ đổi mức giãn đã chuyển từ 10 xuống 1 lần. Phải kiểm soát cả hai biến. Mười vị trí là phép thử độ nhạy, không phải mười cửa độc lập.

## 8. Dời ghế rồi đặt lại, lối đi có đổi theo?

### Kiểm tra cả ba trạng thái trong cùng một cảnh

Dùng cửa 90 cm ở mục 7. Ghế là hộp động 32 × 32 × 85 cm, khối lượng 4 kg, ID 3. Đặt ghế giữa cửa, dùng [thao tác dời vật của World2](../src/world2/proxy/edit.py) đưa tâm ghế sang trái 60 cm và về phía đích 60 cm, rồi đưa ghế trở lại. Mỗi lần đều kiểm tra điểm tựa, giữ ID và xác nhận bản gốc không đổi.

Khi ghế ở giữa, mỗi bên chỉ còn 29 cm. Khi ghế đã dời, đường thẳng qua tâm cửa cách mép ghế gần nhất 44 cm và cách trụ 45 cm. Hai trạng thái có đáp án hình học rõ ràng cho đĩa thử bán kính 40 cm.

| Ô lưới | Ghế chắn cửa, có đường | Đã dời, đích hợp lệ | Đã dời, tới đích | Đặt lại, có đường |
|---|---:|---:|---:|---:|
| 10 cm | 0/10 | 0/10 | Chưa chạy | 0/10 |
| 5 cm | 0/10 | 10/10 | 10/10 | 0/10 |
| 2,5 cm | 0/10 | 10/10 | 10/10 | 0/10 |

Các hàng cùng lọc theo chiều cao và giãn 40 cm theo trục. [A* thực thi](../src/world2/eval/navigation_baseline.py) dùng tư thế chuẩn, hướng ban đầu theo trục y dương, 12 khung/giây, tối đa 120 khung, tới đích khi cách dưới 20 cm. Lưới 10 cm loại ngay điểm đích sau khi dời ghế. Dời theo hướng y chỉ 40 cm thì 9/10 đích hợp lệ trên lưới này, nhưng vẫn chưa có đường.

### Đến đích vẫn có thể hụt khoảng cách yêu cầu

Khoảng cách nhỏ nhất từ tâm robot tới mép trụ hoặc ghế ở các khung đã chạy, với ô 5 cm và độ dịch ngang lần lượt từ 0 đến 9 cm, tính bằng cm.

| Dịch ngang | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gần nhất | 42,44 | 43,47 | 44,49 | 39,56 | 40,77 | 44,00 | 44,00 | 44,63 | 39,56 | 40,77 |

**Có hai lần tâm robot cách trụ dưới 40 cm.** Mức hụt khoảng 4,4 mm so với bán kính thử chưa chứng minh có va chạm. Đây là phép đo tại từng khung trên hình học biết trước. Cần kiểm tra cả đoạn giữa hai khung và hình dạng thân khi quay trước khi chọn ô lưới. Thử nghiệm này chưa xét sai số từ ảnh, JEPA hay robot thật.

## 9. So sánh đường đi trên cùng một tập điểm

Trên bản dựng `living_room` v3, tạm bỏ vật thể, giữ sàn và bốn tường, ô 10 cm, yêu cầu giãn 35 cm. Lấy một điểm mỗi ô trống, cách góc có tọa độ nhỏ nhất 2,5 cm theo hai trục. Từ 10 439 điểm, cố định **9 592 884 cặp không thứ tự** cách nhau 1-3 m, tính bằng chỉ số nguyên.

Đặt lại 69 vật và lớp phủ ảnh. Luôn tính cả 10 vật động. Khi bật lọc chiều cao (H), bỏ vật tĩnh nằm hẳn trên 40 cm. “Hai đầu” đếm cặp có cả hai đầu trống. “Nối được” đếm tập con cùng miền liên thông. Giữ nguyên đầu mút bị chặn.

| Ngưỡng phủ | H | Ô / giãn theo trục | Sàn trống | Hai đầu | Nối được |
|---|---|---|---:|---:|---:|
| 0,1 | Tắt | 10 / 40 cm | 0,72 m² | 216 | 3 |
| 0,1 | Bật | 10 / 40 cm | 1,89 m² | 2 378 | 679 |
| 0,1 | Tắt | 5 / 40 cm | 0,96 m² | 425 | 4 |
| 0,1 | Bật | 5 / 40 cm | 2,33 m² | 3 686 | 987 |
| 0,1 | Tắt | 5 / 35 cm | 1,76 m² | 1 870 | 31 |
| 0,1 | Bật | 5 / 35 cm | 3,86 m² | 14 190 | 2 236 |
| 0,005 | Tắt | 10 / 40 cm | 20,52 m² | 264 255 | 147 473 |
| 0,005 | Bật | 10 / 40 cm | 29,33 m² | 582 454 | 380 753 |
| 0,005 | Tắt | 5 / 40 cm | 22,80 m² | 312 526 | 196 563 |
| 0,005 | Bật | 5 / 40 cm | 31,72 m² | 658 230 | 534 239 |
| 0,005 | Tắt | 5 / 35 cm | 28,24 m² | 474 078 | 281 120 |
| 0,005 | Bật | 5 / 35 cm | 37,63 m² | 903 264 | 708 378 |

**Ở cả hai ngưỡng, lọc chiều cao giúp nối thêm nhiều cặp hơn chỉ giảm kích thước ô** khi giữ mức giãn 40 cm trong phòng này. Dời điểm lấy mẫu từ 2,5 sang 7,5 cm ở ngưỡng 0,1 làm kết quả 987 thành 911 và 4 thành 0.

**Nhiều cặp dùng chung điểm.** Một số đầu mút nằm trong đồ vật khi đặt lại nội thất. Kết quả CPU chỉ đo tính liên thông. Vùng mới mở ở 0,005 cần được kiểm tra ngoài đời trước khi kết luận về khả năng đi qua.

## 10. Vì sao có thể nhận kết quả 0/20?

### Ba câu hỏi cần ghi riêng

1. **Chọn được mục tiêu?** [Bộ lấy mẫu](../src/world2/eval/planning_eval.py) thử tối đa 50 lần cho mỗi mục tiêu. Mỗi lần chọn độc lập hai tâm ô trống, yêu cầu khoảng cách từ 1 đến 3 m và A* có đường nối.
2. **Thực thi được?** Đường trên bản đồ có thể thất bại khi robot quay, định vị sai hoặc một chuyển động bị từ chối. Cần đếm riêng số lượt được bắt đầu và số lượt chạy đủ quy trình.
3. **Đến đích?** [M4.planning](../configs/gates.yaml) dùng vị trí ước lượng bằng tích lũy chuyển động, yêu cầu tỷ lệ tới trong phạm vi 0,5 m đạt ít nhất 50% trên 20 lượt đã thực hiện đầy đủ. Lượt đã chạy nhưng không tới đích vẫn thuộc mẫu đánh giá.

### Kiểm tra chéo bằng A*

Với 72 ô trống của cấu hình lịch sử, xét toàn bộ 2 556 cặp khác nhau. 216 cặp đạt khoảng cách theo chỉ số nguyên, ba cặp có đường. Khi dùng đúng tọa độ và phép so sánh số thực trong mã, còn 215 cặp đạt khoảng cách và **hai cặp có đường**. Một độ dài đúng 1 m trở thành `0.9999999999999992` m. Hiệu ứng biên này không giải thích hết sự phân mảnh.

Gọi N là số ô trống và C là số cặp không thứ tự thỏa mãn trên lưới riêng của từng phương án. Với cách rút có hoàn lại, xác suất một lần thử hợp lệ là `p = 2C/N²`. Xác suất chọn được mục tiêu trong 50 lần là `q = 1 - (1 - p)^50`.

| Ô 10 cm, tính mọi vật | N | C theo mã | Kỳ vọng trên 20 | Đã chọn, seed 0 và 1 |
|---|---:|---:|---:|---:|
| Ngưỡng 0,1 | 72 | 2 | 0,76 | 0 và 0 |
| Ngưỡng 0,005 | 2 052 | 146 596 | 19,46 | 20 và 18 |

Với ngưỡng 0,1, xác suất không chọn được mục tiêu nào xấp xỉ 46,2% nếu các lượt độc lập. [Báo cáo gốc](results/living_room.md) lưu `fail` với 20 mục tiêu bị bỏ qua. Theo [ADR-043](../memory/DECISIONS.md), đánh giá lại cùng bằng chứng sẽ là `pending`. [Kiểm tra A* riêng](runbooks/phone-capture.md) ở 0,005 đã tới 20/20 với seed 0. [Ngưỡng riêng 0,005](../configs/scene/living_room.yaml) đã có ở cả bước tạo chuỗi và đánh giá cho phòng này theo ADR-048. Hồ sơ chưa có số đo M4 mới.

## 11. Khi nào một vùng sàn được coi là đi được?

### Tách độ phủ ảnh khỏi khả năng đi qua

[Cách tính hiện tại](../src/world2/sim/occupancy.py) đếm tâm Gaussian trong cột cao từ -0,2 đến 3 m, gom theo ô 20 cm và làm mượt trên 1 m. Ngưỡng là một phần của phân vị 90 trong các ô có mật độ dương. Một bức tường nhiều chi tiết có thể cho mật độ cao. Nền trơn đã quay kỹ có thể cho mật độ thấp.

Ở lưới 10 cm, [kiểm tra điểm sàn](06-reconstruction-review.md) tìm được điểm thưa đáng tin trong khoảng ngang dưới 25 cm tại **68/72** ô trống ban đầu, nhưng chỉ **378/1 980** ô mở thêm khi hạ ngưỡng. Điểm sàn nằm cách mặt phẳng khớp dưới 5 cm và thỏa điều kiện điểm thưa ở mục 4. Thiếu điểm có thể do nền ít họa tiết. Có điểm sàn cũng chưa loại trừ thanh ngang chắn thân robot.

| Lớp bằng chứng đề xuất | Khi nào cập nhật? | Khi dời ghế |
|---|---|---|
| Quan sát được | Lưu camera nguồn, vùng nhìn, độ sâu, độ phân tán và chất lượng ảnh. | Phần nền mới lộ giữ cờ thiếu ảnh nếu chưa có góc nhìn khác. |
| Trống, bị chiếm, chưa biết | Tích lũy tia tin cậy tới trước bề mặt, đánh dấu dải bề mặt, giữ phần bị che là chưa biết. | Bỏ đóng góp cũ của ghế. Chỉ khôi phục vùng trống khi có bằng chứng riêng. |
| Có thể đi với robot cụ thể | Cần mặt đỡ, đủ khoảng hở cho thân khi quay và bằng chứng ở toàn bộ chiều cao liên quan. | Cập nhật cả lối vừa mở lẫn lối bị ghế chặn. Kiểm tra lại đường cũ. |

Nên so [bản đồ ba trạng thái kiểu OctoMap](https://octomap.github.io/) với hai ngưỡng mật độ trên cùng dữ liệu, giữ cố định kích thước robot. Chỉ ghi nhận khoảng trống đến trước dải bất định quanh điểm cuối tia. Khi các góc nhìn xung đột, đánh dấu cần kiểm tra. Nhiều ảnh dựng lại từ cùng mô hình vẫn có thể cùng sai.

[Bước gán mặt nạ hiện tại](../src/world2/stages.py) truyền `None` cho độ sâu nên dùng [bộ đệm độ sâu từ tâm](../src/world2/proxy/lift.py) với dung sai 20 cm ở bước này. Muốn đánh giá độ sâu mới phải kiểm tra riêng sự thay đổi của ID, vùng che và đường đi. Giữ vùng do mô hình sinh thêm tách khỏi vùng quan sát theo [S7](specs/S7-few-view-worlds.md) và [S8](specs/S8-single-image-worlds.md).

## 12. Khi nào cần dựng bề mặt chi tiết hơn?

### Xác định lỗi trước khi chọn cách dựng bề mặt

| Vấn đề trong báo cáo đầu vào | Đối chứng nên thử | Dấu hiệu phải bác bỏ |
|---|---|---|
| Gai, mặt gập hoặc lưới tự cắt | Kiểm tra sai tư thế, vật động và bước nhảy độ sâu ở biên. So hộp ghép với bề mặt hợp nhất từ nhiều góc. | Ít tam giác lỗi hơn nhưng mất chân bàn, tạo mặt chắn cửa hoặc làm thay đổi tiếp xúc chuẩn. |
| Sàn có dốc và cầu thang | Đo riêng độ cao cổ bậc, chiều sâu mặt bậc, góc dốc và chiếu nghỉ. So mô hình từng bậc với bản đồ cao độ. | Bậc đầu hoặc cuối biến mất, bậc không đều bị ép đều, lệch cao độ ở chỗ ghép. |
| Gương, nền bóng hoặc ướt | Đo cùng hình học ở hai điều kiện ánh sáng. Tách vùng phản chiếu, thử giảm trọng số khi các góc nhìn mâu thuẫn. | Hình phản chiếu thành lỗ, mặt đỡ hay lối đi giả. Vùng chưa biết tăng nhưng không được báo. |
| Thay đổi độ cao máy | Thử A, B và C ở mục 5 trên cùng đường quay, gồm một lượt giữ máy ngang và một lượt nâng hạ. | Cải thiện ở mốc dùng để căn tỷ lệ nhưng xấu hơn ở mốc giữ riêng. |

Với sàn có một cao độ tại mỗi tọa độ ngang, [heightfield của MuJoCo](https://mujoco.readthedocs.io/en/latest/XMLreference.html#asset-hfield) là ứng viên gọn. Gầm bàn và phần nhô ra cần nhiều lớp. [StairNetV3](https://arxiv.org/abs/2308.06715) tách cạnh, mặt bậc và cổ bậc với hỗ trợ cảm biến sâu. Trước mắt coi bậc là giới hạn di chuyển của đế phẳng.

**Chỉ hợp nhất độ sâu khi đã kiểm tra tư thế camera.** [TSDF](https://graphics.stanford.edu/papers/volrange/paper_1_level/gamma-corrected/paper.html) tích lũy khoảng cách có dấu có trọng số trong dải hẹp quanh bề mặt. [Open3D](https://github.com/isl-org/Open3D/blob/main/docs/tutorial/t_reconstruction_system/integration.rst) yêu cầu độ sâu và tư thế đã biết. Sai số chung giữa các ảnh có thể tồn tại sau hợp nhất. [Voxblox](https://arxiv.org/abs/1611.03631) phân biệt TSDF với trường khoảng cách Euclid dùng cho lập đường.

**Trước và sau khi giảm số tam giác**, đo tỷ lệ mặt suy biến, tự cắt, pháp tuyến sai và cụm rời. Lặp lại phép thử đi qua cửa, chạm trụ và giữ vật đứng yên ngay trong bộ mô phỏng. Chỉ giảm số mặt nếu hình học quan trọng vẫn được bảo toàn.

**Độ bóng chưa đủ để suy ra ma sát.** [Mirror3D](https://3dlg-hcvc.github.io/mirror3d/) ghi nhận lỗi độ sâu ở gương. Mức độ ảnh hưởng trên nền ướt của World2 cần đo riêng. [Tham số vật lý hiện tại](../src/world2/proxy/priors.py) là giả định theo loại vật. Có thể quét một khoảng ma sát để xem quyết định có đổi. Muốn ước lượng giá trị thật cần quan sát tương tác có điều kiện đã biết, như bài toán [nhận dạng hệ thống](https://gradsim.github.io/).

## 13. JEPA đóng góp gì cho suy luận không gian?

### Giá trị cần chứng minh là quyết định tốt hơn

World2 học dự báo biểu diễn của các khung tương lai theo hành động từ chính các chuỗi mô phỏng của cảnh. Nếu lưới từ chối một bước đi hợp lệ, mô hình học có thể dự báo đúng sự từ chối đó. Cần đánh giá riêng mức khớp với bộ mô phỏng và mức khớp với địa điểm thật.

| Bằng chứng đã lưu | Kết quả | Điều còn thiếu |
|---|---|---|
| [S2, phòng chuẩn](03-eval-plan.md) | Cùng 80 đích, có bộ phát hiện bước bị chặn đạt 79, bỏ bộ này đạt 78, A* thực thi đạt 73. | Khoảng 95% của chênh lệch số đích khi bỏ bộ phát hiện từ -4 đến +2. Chưa cô lập được lợi ích của nó. |
| [S3, sửa vật thể](03-eval-plan.md) | Bộ chấm tính hợp lý đạt AUROC 0,5692 trên 21 cặp khác nhau từ bảy vật. Khoảng 0,4331-0,6916 chứa 0,5. | Chưa chứng minh được khả năng phát hiện vật lơ lửng hoặc xuyên vật chỉ từ điểm dự báo. |
| [S4, định vị lại](runbooks/phone-capture.md) | Sai lệch trung vị 22,42 cm với ảnh thật, 23,16 cm với ảnh dựng đối chứng. Cả hai vượt mốc 10 cm. | Theo ADR-048, cần cải thiện phép tìm tư thế trên đối chứng trước khi quy lỗi cho ảnh thật. |

**Để cô lập ảnh hưởng của định vị**, giữ cố định bản đồ, cặp điểm, hướng xuất phát và ngân sách hành động. So A* thực thi, bộ lập kế hoạch lấy mẫu chuỗi hành động (CEM) có và không có bộ phát hiện bước bị chặn. Chạy từng nhánh với tư thế chuẩn trong mô phỏng rồi với tư thế ước lượng. Sau đó giữ nguyên mô hình, dời một vật để mở hoặc đóng đường. Chấm cả thành công và số quyết định sai.

[V-JEPA 2](https://arxiv.org/abs/2506.09985) nghiên cứu dự báo có điều kiện hành động. [RT-2](https://arxiv.org/abs/2307.15818) liên kết ảnh, ngôn ngữ và hành động. [Rudin và cộng sự](https://arxiv.org/abs/2109.11978) học điều khiển chân trong mô phỏng. Các cách học có thể phối hợp. Chưa có cơ sở để hứa giảm số giờ trình diễn hay ấn định một tần số điều khiển cho mọi robot.

[Đế robot](../src/world2/proxy/compile_mjcf.py) có kích thước 50 × 40 × 30 cm. [Bộ điều khiển](../src/world2/sim/actions.py) đặt tư thế theo lệnh và kiểm tra lưới. Đỉnh đầu cao 40 cm, phần đầu không tham gia va chạm. Camera mô phỏng cao 60 cm. Mức lọc 40 cm cần xét lại nếu có cảm biến thật nhô lên. Mô hình chưa kiểm tra thăng bằng hay trượt bánh.

## 14. Bộ thử nào đủ để phân biệt các phương án?

### Mỗi tập dữ liệu trả lời một câu hỏi riêng

| Nguồn | Dùng để trả lời | Giới hạn |
|---|---|---|
| [SimRoom](../src/world2/capture/synthetic.py) và khung cửa mục 7 | Độ sâu, tiếp xúc, kích thước và lối đi có đúng khi đã biết hình học chính xác? | Cảnh đơn giản, ít phản chiếu và ít sai lệch camera. |
| [ETH3D](https://www.eth3d.net/documentation) và [ARKitScenes](https://machinelearning.apple.com/research/arkitscenes) | Kiểm tra độ đầy đủ, khoảng cách tới bề mặt quét và hộp 3D ở những cảnh có nhãn. Nhánh RGB chỉ nhận ảnh màu. | Cần cố định hệ quy chiếu, mặt nạ hợp lệ và đúng phần có tham chiếu. Không đo ma sát. |
| [TUM VI](https://arxiv.org/abs/1804.06120) | Kiểm tra nhánh quán tính bằng ảnh và IMU đồng bộ, so quỹ đạo ở đoạn có chuẩn. | Khác cảm biến điện thoại. Chỉ dùng một camera nếu so với chế độ đơn mắt. |
| Hai địa điểm đo trực tiếp | Kiểm tra vị trí vật, cửa, lối đi và quyết định sau chỉnh sửa dựa trên kích thước thật. | Thử khả năng lặp lại ở quy mô nhỏ. Chưa đại diện mọi nơi. |

### Đề cương thu thập thử nghiệm [estimate]

**Thử trên hai phòng, mỗi phòng ba lượt quay độc lập.** Dùng phòng thứ nhất phát triển, giữ nguyên phòng thứ hai để kiểm tra sau khi khóa phương pháp. Quay một vòng bình thường, một vòng đổi độ cao và một vòng đổi góc nhìn có che khuất. Ghi cả lần không dựng được, thiết bị, ống kính, thời gian, chiều cao máy và chuyển động trong cảnh.

**Chọn 24 cặp điểm cố định mỗi phòng.** Chọn 8 cặp giữ nguyên kết quả, gồm 4 cặp thông và 4 cặp bị chặn. Thêm 8 cặp đổi kết quả sau chỉnh sửa, chia đều mở và đóng, 4 cặp gần giới hạn và 4 cặp thiếu quan sát. Dùng một sơ đồ đo độc lập để xét cả đường vòng. Nếu bài thử chỉ xét một cửa, quy định hành lang phải đi qua trước khi chấm.

**Giữ riêng một đường quay đánh giá trước khi chạy COLMAP.** Đo trạng thái sau khi dời ghế, nhưng chỉ cấp cho mô hình thao tác dời và tư thế đích. Giấu ảnh hậu kiểm, mặt nạ và các chiều dài đối chiếu. Ghi kết quả trước khi mở nhãn. Việc dựng không thành công ở phòng thứ hai cũng là kết quả.

## 15. Đo thế nào để tránh một kết luận sai?

### Khóa tiêu chí trước khi xem kết quả

Đo độc lập mặt bằng, bề rộng hẹp nhất, gầm thấp nhất và khoảng cách hai bên đường. Lặp lại phép đo, lưu độ phân giải dụng cụ và độ chênh giữa người đo. Với cửa 90 cm và bán kính 40 cm, tâm đi giữa chỉ còn dư 5 cm mỗi bên. Nếu sai số tổng hợp của bề mặt, tư thế và đường đi có thể vượt phần dư, ghi nhận chưa đủ bằng chứng. Tách riêng trường hợp bản thân số đo chuẩn còn mơ hồ.

| Đại lượng | Cách tính đề xuất | Lỗi cần phát hiện |
|---|---|---|
| Tỷ lệ và khoảng hở | Chia sai số tuyệt đối cho độ dài chuẩn khi chuẩn dương. Báo thêm độ lệch có dấu theo cm, trung vị và phân vị 90 theo nhóm. | Đúng tỷ lệ chung nhưng sai cửa hẹp nhất hoặc sai cao độ. |
| Đường báo thông sai | Số đường đã trả về vi phạm khoảng hở đo độc lập chia số đường trả về có thể kiểm tra. Tách đường băng qua vùng chưa biết. | Có đường vòng hợp lệ nhưng tuyến cụ thể xuyên vật. |
| Bỏ sót và từ chối | Số bài có đường trả về hợp lệ chia số bài thực sự có lối đo được. Báo thêm tỷ lệ từ chối trên toàn bộ yêu cầu. | Tránh sai bằng cách chặn tất cả. |
| Bản đồ và vật thể | IoU vùng trống, ô báo trống sai trên tổng ô báo trống có nhãn, tỷ lệ chưa biết, IoU theo ID, độ dịch lúc sửa và sau khi ổn định. | Trung vị che lỗi một vật hoặc biến vật động thành tĩnh. |
| Tác vụ sau chỉnh sửa | Số cặp có quyết định đúng cả hai trạng thái chia số cặp có nhãn trước và sau. Tách mở, đóng và giữ nguyên. | Kết quả đúng một nửa do luôn báo cùng trạng thái. |

**Khi mẫu số bằng 0, ghi “chưa đo được”.** Nếu một cửa bị chặn có chuẩn rõ ràng lại được cho đi qua, dừng đề xuất mở rộng vùng trống và điều tra. [S7 mục 6.7](specs/S7-few-view-worlds.md) yêu cầu số lần băng vùng chưa biết bằng 0 trong phạm vi S7. Các tỷ lệ bổ sung ở đây chỉ phục vụ nghiên cứu.

**So sánh trên cùng cặp điểm.** Báo riêng từng phòng, từng lượt quay và từng ID. Hàng triệu cặp lưới trong hai phòng vẫn chỉ đại diện hai phòng. Ngay cả 0 lỗi trong 20 phép thử độc lập cùng xác suất lỗi vẫn cho cận trên một phía 95% khoảng 13,9%, theo `1 - 0,05^(1/20)` từ [phân bố nhị thức](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).

## 16. Có nên đặt mục tiêu 4 GB và tuyến dài 224 m?

### Xác minh tuyên bố Real2Sim3D

[Bản ghi Real2Sim3D ngày 11/12 của FirstSited](https://firstsited.com/launch/zjqxo3qx/real2sim3d-spatial-intelligence-cho-physical-ai) mô tả dựng cảnh theo mét, có lưới va chạm và thử MuJoCo. Bộ số **4 GB VRAM, khoảng 180 khung trên 224 m** cùng danh sách định dạng xuất đến từ báo cáo đầu vào, còn ở mức `[verify]`. Chưa xác định được mã phiên bản, dữ liệu đo chuẩn và nhật ký bộ nhớ cho cùng một lần chạy.

Nếu 180 khung gồm hai đầu của tuyến 224 m và được lấy đều theo quãng đường thì có 179 khoảng, trung bình 1,25 m mỗi khoảng. Con số này không cho biết độ chồng ảnh, khung trung gian dùng để theo dõi camera hay tỷ lệ tuyến tái tạo thành công.

### Chi phí thực tế của World2

[Dự án nhắm đến T4 16 GB](02-kaggle-orchestration.md). [Lần chạy điện thoại đã lưu](runbooks/phone-capture.md) dùng 7 000 bước với 600 000 Gaussian. Tổng thời gian các công đoạn dùng GPU theo cách cộng của dự án là 2,254 giờ. Dựng cảnh và vật thể chiếm khoảng 0,345 giờ, huấn luyện JEPA 1,192 giờ. Hai phiên dựng vật thể lỗi thêm 0,287 giờ. Chưa tính khởi động, chờ và số GPU chạy đồng thời. [NFR-1](05-prd.md) đề xuất 6 giờ cho cảnh quay dày, không gồm bộ tinh chỉnh hình ảnh.

| Câu hỏi cần đo | So sánh công bằng |
|---|---|
| Từng công đoạn có vừa 4 GB? | Giữ cùng ảnh và độ phân giải. Ghi đỉnh bộ nhớ thiết bị, RAM, thời gian, dữ liệu chuyển qua CPU, lỗi và phần phải chạy lại. Tách tái tạo khỏi huấn luyện JEPA. |
| Chia tuyến có làm hỏng tỷ lệ? | So đoạn ngắn có và không chia, rồi tăng chiều dài. Thử TSDF cục bộ theo cửa sổ trượt, chuyển khối cũ sang RAM. Kiểm tra mốc chung ở hai phía đường nối và mỗi 20-30 m `[estimate]`. |
| Giảm bộ nhớ có giữ được tác vụ? | So [giảm số Gaussian và nén biểu diễn](https://repo-sam.inria.fr/fungraph/reduced_3dgs/) với bản chuẩn. Đo lại độ sâu, cửa, ID và vùng chưa biết. Kích thước tệp nhỏ chưa chứng minh đỉnh VRAM huấn luyện thấp. |

**Giữ T4 làm mốc so sánh.** Chỉ mở nhánh 4 GB nếu cần phục vụ thiết bị đó hoặc có dữ liệu tái lập. Xuất OBJ, GLB, STL, MJCF hay [USD Physics](https://openusd.org/release/api/usd_physics_page_front.html) cần thử lại đơn vị, trục, hình va chạm và tiếp xúc trong hệ đích.

## 17. Quyết định trước khi thiết kế triển khai

> **Nên chuyển sang thiết kế phép đo cho phòng một tầng.** Trường hợp đầu tiên là một lối đi đổi trạng thái sau khi dời vật. Giữ các thay đổi thuật toán ở dạng giả thuyết đến khi có dữ liệu đo độc lập.

| Ưu tiên và giả thuyết | So sánh cần khóa trước | Khi nào đổi hướng? |
|---|---|---|
| 1. Sai lệch xuất hiện khi đổi hệ tọa độ | Xoay cảnh và camera cùng nhau trên GPU, kiểm tra màu, độ sâu và phép quay ngược. So mốc chiều cao với một độ dài đo thật. | Nếu ảnh đã bất biến, chuyển sang kiểm tra tư thế camera. Nếu chiều dài sai theo vị trí, kiểm tra trôi và mặt sàn. |
| 2. Hình dạng vật và cách chiếu xuống sàn làm mất lối đi | Hộp đơn và hộp ghép, có và không lọc chiều cao, cùng mức giãn. So trên cửa rộng, hẹp, thấp và sau khi dời ghế. | Bác bỏ nếu mở sai một lối đã xác nhận bị chặn, mất ID, hoặc buộc cố định vật cần dời. |
| 3. Quan sát theo tia phân biệt sàn trống với vùng chưa rõ | So hai ngưỡng mật độ và bản đồ ba trạng thái. Giữ cố định danh sách cặp, thân robot, nguồn độ sâu và tập góc nhìn. | Nếu chỉ tăng số đường bằng cách đi vào vùng chưa biết, yêu cầu quay bổ sung. Nếu sai ở biên dù đủ góc, thử mô hình bề mặt. |
| 4. Dự báo giúp robot đạt mục tiêu | So các nhánh mục 13 trên cùng bản đồ đã kiểm tra. Ghi chi phí, sai số định vị, số lần bị chặn và số lượt hoàn tất. | Nếu lợi ích mất đi khi giữ tư thế và ngân sách như nhau, chưa có cơ sở tăng chi phí huấn luyện. |

**Khi nào thay công nghệ?** Nếu sai số bề mặt còn chi phối, thử [2DGS](https://surfsplatting.github.io/) dùng đĩa định hướng hoặc [DN-Splatter](https://arxiv.org/abs/2403.17822) bổ sung ràng buộc độ sâu và pháp tuyến. Giữ cùng tư thế và tách riêng nhánh dùng cảm biến. Nếu lỗi xảy ra sớm ở khâu dựng từ ít ảnh, đưa [VGGT](https://arxiv.org/abs/2503.11651) vào nhánh [S7](specs/S7-few-view-worlds.md) sau khi xem điều kiện sử dụng và bộ nhớ T4.

**Để chốt phương án**, nhóm cần bộ dữ liệu có mốc đo giữ riêng, bảng lỗi theo vật và cặp điểm, kết quả đối chứng lặp lại được ở phòng thứ hai, chi phí và giới hạn sử dụng. Với bản đồ, đề xuất chỉ cân nhắc đổi mặc định nếu có thêm cặp đúng ở cả hai phòng, không phát sinh lối thông sai hoặc lượt đi qua vùng chưa biết, vẫn giữ được vật cần sửa và đáp ứng ngân sách đã chọn. Quyết định thay tiêu chí thuộc quy trình ADR của World2.

## 18. Phụ lục kiểm chứng và tái lập

### Mốc dữ liệu

Báo cáo lập ngày 14/12/2026 trên `1f834eb`. Kết quả lưu trong [kế hoạch đánh giá](03-eval-plan.md) và [hồ sơ S4](runbooks/phone-capture.md) có phiên bản chạy riêng. Các mục 4-6 dùng lại [phân tích CPU trước đó](06-reconstruction-review.md) và [nhật ký ngày 14/12](../memory/SESSION_LOG.md). Các phép đối chứng ở mục 7-10 chạy cục bộ, không huấn luyện lại. Không có ảnh riêng tư nào trong tài liệu.

| Đầu vào hoặc phép thử | Chi tiết để lặp lại |
|---|---|
| Môi trường | Python 3.13.7, NumPy 2.5.4, SciPy 1.18.1, OpenCV 5.0.0, MuJoCo 3.17.0. |
| Cảnh điện thoại | `living_room`, proxy v3. Tiền tố SHA-256 của `scene_program.json` là `c80fdc45220dc9ab`, của `splats.pt` là `60438700c4d2d089`. Dùng tâm Gaussian đã căn chỉnh. |
| Khung cửa tổng hợp | Sàn từ -0,8 đến +0,8 m theo x và -1,6 đến +1,6 m theo y. Cửa tâm (x, 0). Hai đầu (x, -0,95) và (x, 0,95) m. Tịnh tiến cùng x, không dùng mặt nạ độ phủ. |
| Cặp điểm cố định | [Lưới](../src/world2/sim/occupancy.py) chung gốc, đệm 0,5 m. Xét một lần mỗi cặp có tổng bình phương chênh chỉ số hàng và cột từ 100 đến 900. Không cho [A*](../src/world2/sim/planner.py) tự dịch điểm bị chặn sang ô khác. |
| Lấy mẫu gốc | [Chọn điểm](../src/world2/sim/rollout.py) ở tâm ô. Gọi [sample_episodes](../src/world2/eval/planning_eval.py) với 20 đích, seed 0 rồi 1, nhiễu hướng 0,8 rad, khoảng cách 1-3 m. Giữ so sánh số thực gốc. |

Vì A* cấm cắt góc, mỗi bước chéo hợp lệ thay được bằng hai bước dọc trục trống. Liên thông bốn hướng đủ để xét có đường. Đã so lại số cặp bằng hai cách, đếm láng giềng theo khoảng cách và dịch lưới theo mọi độ lệch hợp lệ. Kiểm tra trực tiếp A* trên tập ô gốc và trên mẫu từ các lưới thay thế.

Nguồn đối chiếu gồm tài liệu dự án, bài báo gốc, bản thảo và hướng dẫn chính thức. Liên kết đặt cạnh nhận định. `[estimate]` là đề xuất cần hiệu chỉnh, `[verify]` là thông tin chưa xác minh độc lập. [Sổ quyết định](../memory/DECISIONS.md) và [cấu hình nghiệm thu](../configs/gates.yaml) tiếp tục có hiệu lực.
