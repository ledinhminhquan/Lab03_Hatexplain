# HateXplain — Machine Learning Lab 03, Nhóm 13

Thí nghiệm tái lập *HateXplain* (Mathew và cộng sự, AAAI 2021) cho bài toán phân loại bài đăng thành `hatespeech`, `offensive` và `normal`. Ngoài nhãn lớp, bộ dữ liệu có các token được người gán nhãn đánh dấu làm căn cứ (*rationale*). Mã đánh giá mô hình ở cả hai mức: dự đoán đúng nhãn và chọn đúng token.

Repo này gồm mã, kiểm thử và kết quả của 101 lượt chạy. Có thể đọc kết quả đã lưu ngay trên GitHub. Các bước dưới đây dành cho người muốn chạy lại trên máy.

## Kết quả và phạm vi

| Câu hỏi | Kết quả | Bảng đối chiếu |
|---|---|---|
| Có tái lập được BiRNN-HateXplain? | Với λ = 100, macro-F1 là 0,624 và AUROC là 0,806. Bài báo công bố 0,629 và 0,805. | [Tái lập Bảng 5](results/table5_reproduction.md) |
| Mô hình có chuyển sang Davidson được không? | Trên cùng tập test Davidson, BERT học từ HateXplain đạt macro-F1 0,448. BERT học từ Davidson đạt 0,752. | [Đánh giá chuyển miền](results/davidson.md) |
| Sửa giám sát attention có giúp không? | Ở λ = 100, BiRNN tăng token-F1 0,005 nhưng giảm macro-F1 0,029. BERT tăng token-F1 0,032 nhưng cận dưới của chênh lệch macro-F1 là −0,012, thấp hơn ngưỡng −0,010. Cả hai chưa đạt tiêu chí chính. | [Thí nghiệm Option 2](results/option2.md) |

Trong phân tích phụ, BiRNN đạt tiêu chí khi chọn λ riêng cho mỗi nhánh trên validation. Cấu hình, kết quả theo seed và các khoảng tin cậy nằm trong cùng bảng Option 2.

## Môi trường

Các phiên bản trong `requirements.txt` được ghim cho Python 3.11–3.13. Lệnh minh họa dùng PowerShell. Chạy từ thư mục chứa README này.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\hx.exe --help
```

Hai bộ kiểm thử sau chạy được bằng dữ liệu nhỏ trong test. Dùng `-rs` để xem lý do nếu một test cần dữ liệu ngoài và được bỏ qua.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs tests/test_losses.py tests/test_gt_attention.py
```

## Dữ liệu

`hx data` lấy bản dữ liệu HateXplain đã ghim, kiểm SHA-256 và dựng cache. `--glove` bổ sung GloVe 840B cho BiRNN, với bản tải khoảng 2,18 GB. Máy mới cần mạng ở lần chuẩn bị đầu.

```powershell
.\.venv\Scripts\hx.exe data --glove
```

Theo mặc định, dữ liệu nằm ở `data/`. Biến `HX_DATA_DIR` cho phép dùng cache có sẵn ở vị trí khác. `runs/` chứa checkpoint và đầu ra của lượt huấn luyện tại máy. Cả hai thư mục đều thuộc môi trường cục bộ.

## Chạy một lượt trên CPU

Ví dụ dùng 200 bài đầu mỗi tập và một epoch. Điểm của lượt này để kiểm tra quy trình. Các bảng kết quả phía trên dùng các lượt huấn luyện đầy đủ.

```powershell
$run = Join-Path $env:TEMP ('hx-smoke-' + [guid]::NewGuid().ToString('N'))
$env:CUDA_VISIBLE_DEVICES = '-1'
.\.venv\Scripts\hx.exe train --config configs/birnn_hatexplain.yaml --limit 200 --epochs 1 --out $run
.\.venv\Scripts\hx.exe explain --run $run
(Get-Content -LiteralPath (Join-Path $run 'result.json') -Raw | ConvertFrom-Json).test
```

Để thử nhánh Option 2, thêm `--att-loss ce --tau 0.2` vào lệnh train và dùng một đường dẫn `--out` mới. Hai chỗ tương ứng trong mã là [loss attention](src/hxrepro/losses.py) và [phân phối mục tiêu từ rationale](src/hxrepro/data/gt_attention.py).

## Dataset mới: Davidson 2017 và đánh giá chéo

```powershell
$dataRoot = if ($env:HX_DATA_DIR) { $env:HX_DATA_DIR } else { Join-Path (Get-Location).Path 'data' }
$davidson = Join-Path $dataRoot 'davidson'
New-Item -ItemType Directory -Force $davidson | Out-Null
$url = 'https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/cb50f7e9eb855a99abc51423bf40df0e26d6fe30/data/labeled_data.csv'
Invoke-WebRequest -Uri $url -OutFile (Join-Path $davidson 'labeled_data.csv')
.\.venv\Scripts\hx.exe data --davidson
```

Lệnh giữ những tweet trùng nội dung trong cùng một tập và ánh xạ `neither` sang `normal`. Mô hình chuyển miền dùng trọng số đã học từ HateXplain. Mốc trong miền dùng trọng số huấn luyện trên Davidson. Davidson không có rationale của người gán nhãn.

## Dựng lại bảng

Sau khi có cache HateXplain và Davidson, có thể dựng bảng từ các lượt đã lưu mà không huấn luyện lại. Đường dẫn đầu ra dưới đây tách kết quả kiểm tra khỏi thư mục `results/` đi kèm repo.

```powershell
$runDirs = @(
    'results/r0', 'results/r1', 'results/r2',
    'results/ablation_birnn', 'results/opt2_birnn', 'results/davidson_birnn', 'results/opt2_birnn_best',
    'results/ablation_bert', 'results/opt2_bert', 'results/opt2_bert_2x2', 'results/opt2_bert_lambda',
    'results/davidson_bert', 'results/opt2_bert_best'
)
$out = Join-Path $env:TEMP ('hx-tables-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\hx.exe table --runs @runDirs --out $out
Get-ChildItem -LiteralPath $out
```

## Tìm mã và dữ liệu thực nghiệm

- [src/hxrepro](src/hxrepro/) chứa CLI, tiền xử lý, mô hình, huấn luyện và các độ đo.
- [configs](configs/) và [scripts/run_matrix.py](scripts/run_matrix.py) định nghĩa cấu hình và các nhóm thí nghiệm.
- [notebooks/colab_gpu.ipynb](notebooks/colab_gpu.ipynb) điều phối các lượt GPU. Các ô đầu của notebook hướng dẫn chuẩn bị gói mã và dữ liệu.
- [tests](tests/) chứa kiểm thử phần mềm. Hai danh sách mẫu Davidson đã cố định nằm trong [docs/specs](docs/specs/).
- [results](results/) lưu tóm tắt, dự đoán nén, log và bảng kết quả. Các SHA trong trường môi trường thuộc repo đã dùng khi huấn luyện. Phép kiểm tra khởi tạo theo seed cần lịch sử của repo nguồn (`878d4cc` và `bbc2a0c`). Bản nhập này bắt đầu từ cây mã `51bc168`.

## Tài liệu tham khảo và giấy phép

- B. Mathew, P. Saha, S. M. Yimam, C. Biemann, P. Goyal và A. Mukherjee (2021), *HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection*. [Bài báo AAAI](https://doi.org/10.1609/aaai.v35i17.17745).
- Mã được dùng để đối chiếu với bản phát hành của tác giả nằm ở [third_party/HateXplain](third_party/HateXplain/). Xem [nguồn và phiên bản](third_party/HateXplain/PROVENANCE.md), [giấy phép MIT](third_party/HateXplain/LICENSE) và [giấy phép Apache 2.0 của ERASER](third_party/HateXplain/eraserbenchmark/LICENSE).
- T. Davidson, D. Warmsley, M. Macy và I. Weber (2017), *Automated Hate Speech Detection and the Problem of Offensive Language*. [Nguồn dữ liệu Davidson](https://github.com/t-davidson/hate-speech-and-offensive-language).
