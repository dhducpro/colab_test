# PDP-CR · Sequential TSR và Integrated TSR

[**Mở notebook trên Google Colab**](https://colab.research.google.com/github/dhducpro/colab_test/blob/main/PDPCR_Sequential_vs_Integrated_TSR.ipynb)

Chọn môi trường CPU, chọn **Run all** và cho phép gắn Google Drive. Notebook mặc định chạy toàn bộ 300 lượt. Kết quả nằm trong `MyDrive/PDPCR_TSR_main_v1/`. Mỗi lần chỉ chạy một phiên cho thư mục này. Sau khi ngắt phiên, mở lại notebook và chạy lại từ đầu. Chương trình kiểm tra các tệp đã lưu và chỉ chạy lại lượt còn thiếu hoặc bị hỏng.

## Thí nghiệm

- 30 bộ Li–Lim, mỗi bộ có 10 robot. Mỗi bộ chạy hai phương pháp với cùng 5 seed (0–4). Mỗi phương pháp chạy 5.000 vòng, cùng nghiệm đầu về đội robot và thứ tự nhiệm vụ. Mỗi lần sạc đầy tại kho mất 15 đơn vị thời gian, có thể sạc đồng thời. Dung lượng pin bằng 1,15 lần năng lượng của chuyến kho–lấy–giao–kho dài nhất.
- **Sequential** chọn tuyến và đội bằng thời gian hoàn thành khi bỏ qua pin. Sau đó chốt thứ tự của từng robot và lập lịch sạc.
- **Integrated** xét mức pin và đồng bộ đội khi xếp hạng phương án, sửa tuyến theo pin và thử thêm hoặc bỏ lượt sạc trong tìm kiếm. Bản này giữ lại lịch sạc khả thi đã tìm được nếu bước cuối không cải thiện được lịch.
- Cả hai dùng reroute, reverse, redistribute và gỡ–chèn một hoặc hai nhiệm vụ. Tham số beta bằng 0,3. Sau 300 vòng không cải thiện nghiệm cục bộ thì quay về nghiệm tốt nhất. Sau 600 vòng không cải thiện nghiệm toàn cục thì khởi tạo lại. Nếu không có bước đi hợp lệ trong mẫu, khởi tạo lại ngay.
- Cả hai dùng chung bước hoàn thiện sạc trên tuyến cố định, tối đa 60 giây CPU. Thử chèn sạc khi sắp thiếu pin, quy hoạch động theo tuyến và tìm kiếm cục bộ có tính lại đồng bộ toàn đội. Đây là heuristic. Mỗi lịch lưu ra được kiểm tra lại về năng lượng, số robot, chu trình và thời điểm lấy hàng.
- Kết quả chính sau 5.000 vòng nằm trong `instances.csv`. Tại mỗi mốc 60, 120, 300, 600 giây CPU, chọn phương án tốt nhất đã có trong 90% thời gian đầu và dùng tối đa 10% còn lại để xử lý sạc trên bản sao. Giữ tuyến tốt nhất nếu đủ 5.000 vòng sớm. Từng mốc độc lập và không tác động đến tìm tuyến. Mốc 600 giây không giới hạn thời gian chạy đủ 5.000 vòng.

## Chạy và tiếp tục

Bước đầu chạy seed 0 trên lc102, lr102, lrc102, lc1_2_1, lr1_2_1 và lrc1_2_1 cho cả hai phương pháp. 12 lượt này tính vào 300 lượt. Chế độ `full` tự chuyển sang 288 lượt còn lại. Chế độ `pilot` dừng sau 12 lượt. Đổi sang `full` và giữ nguyên thư mục để chạy tiếp. Chế độ `summary` đọc và kiểm tra lại các kết quả có sẵn.

Chạy ngoài Colab bằng Python 3.10 trở lên có NumPy. Từ thư mục `tsr_main`, dùng các lệnh sau.

```sh
python -m unittest discover -v
python -u run.py --mode smoke --workers 2 --out ./results
python -u run.py --mode full --workers 8 --out ./results
```

Chế độ `smoke` chỉ chạy ba vòng cho hai phương pháp trên lc102 và lưu riêng trong thư mục con. Nếu cấu hình, dữ liệu hoặc mã đã đổi, dùng thư mục kết quả mới. Không gộp các phiên bản khác nhau.

## Đọc kết quả

| Tệp | Nội dung khi hoàn tất |
|---|---|
| `summary.csv` | Theo nhóm 52–55, 103–107 nhiệm vụ và toàn bộ 30 bộ. Số bộ Integrated thắng, hòa, thua và mức giảm trung bình. |
| `instances.csv` | 30 dòng. Trung bình, độ lệch chuẩn mẫu, chờ đồng đội, số lần sạc và thời gian CPU. |
| `checkpoints.csv` | 120 dòng, mỗi bộ có bốn mốc CPU. |
| `paired.csv` | 150 cặp có cùng bộ, seed và mã băm của phân công ban đầu. |
| `runs.csv` | 300 lượt riêng lẻ. |
| `jobs/*.json` | Tuyến, lịch sạc, thời điểm bắt đầu, lịch sử cải thiện và thông số máy của từng lượt. Ký hiệu R là về kho sạc trước nhiệm vụ tiếp theo, N là đi trực tiếp. |

Các bảng tổng hợp chỉ nhận bộ đủ năm cặp. Trong lúc chạy, xem tiến độ ở `runs.csv` và `paired.csv`. Bảng CSV cập nhật sau mỗi 10 lượt và khi kết thúc mỗi giai đoạn. Từng tệp JSON được lưu ngay khi xong một lượt.

`s_mean` và `i_mean` là makespan trung bình của Sequential và Integrated. `gain_pct = 100 × (s_mean − i_mean) / s_mean`, số dương có lợi cho Integrated. Mỗi bộ dữ liệu có trọng số như nhau. `total_cpu_s` gồm tìm tuyến và bước sạc cuối. `job_cpu_s` còn tính cả xử lý các bản sao. Trong `trace`, mỗi bản ghi gồm giây CPU, vòng lặp và giá trị mục tiêu khi tìm tuyến. Với Sequential, giá trị trong trace chưa tính sạc. Dùng các lịch đã kiểm tra trong `final` và `checkpoints` để so sánh hai phương pháp.

## Nguồn dữ liệu và mã

Các cặp tọa độ lấy–giao được chuyển từ [Li–Lim](https://www.sintef.no/projectweb/top/pdptw/li-lim-benchmark/) qua [bản dữ liệu đối chiếu](https://github.com/amkarahalios/dd_vrptw/tree/main/instances). Giữ tất cả cặp lấy–giao, dùng khoảng cách Euclid, bỏ khung giờ. Yêu cầu 1–5 robot cho mỗi nhiệm vụ được sinh một lần và cố định trong `inputs.json`. Tệp này ghi nguồn, SHA-256 và seed sinh dữ liệu tách biệt với seed thuật toán.

Mã kế thừa các phép đổi tuyến, xử lý đồ thị và kiểm tra lịch của dự án PDP-CR trong kho này. Tham khảo Chi Thao Nguyen và cộng sự, *Redistribute neighborhood in the Pick-up and Delivery with Cooperative Robots*, mục 5.2. So sánh Sequential và Integrated cùng quy tắc đo theo pin là thiết kế của thí nghiệm này.

