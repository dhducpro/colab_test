# Gurobi MIP và Battery TSR có gỡ–chèn

[Mở notebook trên Google Colab](https://colab.research.google.com/github/dhducpro/colab_test/blob/main/PDPCR_Battery_MIP_Colab.ipynb) rồi chọn runtime CPU. Chế độ `smoke` kiểm tra một ca. Chế độ `full` chạy 12 ca kho hàng với 6, 8 và 10 tác vụ. Bật `SAVE_TO_DRIVE` để tiếp tục từ các kết quả đã hoàn thành nếu runtime ngắt.

| Phương pháp | Ngân sách mỗi lượt | Số lượt mỗi ca |
|---|---:|---:|
| Gurobi MIP | 600 giây thời gian thực, một luồng | 1 |
| Battery TSR có gỡ–chèn | 120 giây CPU | 5, seed 0–4 |

Hai phương pháp dùng cùng nghiệm greedy đã sửa để khả thi về pin. Gurobi nhận các tuyến của nghiệm này làm MIP start. Mô hình dùng một depot, thời gian sạc đầy cố định và số cổng sạc không giới hạn. Runner sinh cùng 12 instance có khoảng cách nguyên từ các seed cố định và ghi bản sao của từng instance vào kết quả.

## Chạy từ dòng lệnh

```sh
python -m pip install numpy scipy gurobipy==14.0.0
python -u run_battery_mip_study.py --n 6 8 10 --gurobi-seconds 600 --tsr-seconds 120 --seeds 0 1 2 3 4 --workers 1 --out results/mip_benchmark
```

`summary.csv` ghi nghiệm Gurobi, cận dưới, trạng thái tối ưu, MIP gap, nghiệm tại 120 giây và kết quả trung bình, tốt nhất của TSR. Phần chênh lệch của TSR dùng tối ưu đã chứng nhận nếu có, hoặc cận dưới của Gurobi. `tsr_runs.csv` ghi từng seed. Các tệp JSON lưu tuyến robot và lịch sử nghiệm. Runner xác minh lại mọi tuyến trước khi ghi kết quả và dùng lại các kết quả đã ghi khi chạy cùng cấu hình.
