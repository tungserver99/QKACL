# QK-ALC

Post-quantization correction cho Llama-3.1-8B base, W3 group 128. Mỗi layer chạy **một Q-pass rồi một K-pass** khi bật QK. Mỗi pass có nhiều vòng chọn và thử batch. Hidden states của layer sau đến từ prefix đã quantize và correction.

## Chạy thí nghiệm

Tại root repository, với môi trường đã có dependencies, CUDA BF16 và quyền truy cập model/dataset:

```bash
bash run.sh
```

Trên cluster Slurm, submit từ root repository bằng `sbatch run_w3_llama31.sbatch`. Batch script xin 1 GPU, 4 CPU, 48 GB RAM, tối đa 3 ngày trên partition `gpu_container` của account `g26a0039`, rồi gọi đúng `bash run.sh`. Theo dõi output trong file `qkacl-<jobid>.out`. Nếu compute node không có internet, model đầy đủ phải nằm trong Hugging Face cache hoặc trên shared storage. Có thể đặt `QKACL_MODEL_PATH` trỏ tới thư mục model trước khi submit. Nếu cluster đặt giới hạn tài nguyên khác, chỉnh các directive `#SBATCH` theo hướng dẫn của cluster trước khi submit.

Driver Python chạy FP/BF16 một lần, sau đó lần lượt các arm RTN và AWQ trên một GPU. Model mặc định là `meta-llama/Llama-3.1-8B`. Có thể truyền đường dẫn model local, danh sách seed hoặc output root cho driver qua CLI Python. Model gated cần quyền truy cập Hugging Face, có thể dùng `HF_TOKEN` hoặc thông tin đăng nhập Hugging Face đã lưu. Driver kiểm tra dependencies, GPU, quyền đọc model và dung lượng đĩa trước khi chạy. Nó không cài packages.

## Phương pháp

RTN/AWQ quantize các Linear theo group bất đối xứng. Embedding, LM head, norm và bias giữ nguyên. Reference FP của Q/K được lấy trên input của layer từ prefix đã quantize. Q-pass giữ K cố định, sau đó K-pass giữ Q đã correction cố định. Cả hai chỉ chuyển code sang mức kề bù theo pre-round ban đầu, tối đa một lần mỗi weight và có budget 5% mỗi hàng. Scale, zero point và AWQ input scaling được giữ nguyên.

Objective là `J = 0.5 mean_t Var_p(epsilon)`, cộng theo query head. Teacher `p` là softmax của Q/K FP trên cùng input. Epsilon là chênh lệch logit, được centre riêng theo từng query và causal mask. Đây là proxy bậc hai của KL. Diagnostics báo cả KL thật và proxy. Query 0 bị loại khỏi sampling, key 0 vẫn được giữ. RoPE lấy từ model và K-pass cộng đóng góp của mọi query head dùng chung KV head.

Q-pass dùng curvature Kronecker PSD và acceptance độc lập như source. K-pass dùng gradient và diagonal curvature trên cùng subset 32 query mỗi sequence để xếp hạng. Gradient được cập nhật gần đúng bằng đường chéo giữa các lần refresh chính xác mỗi 5 vòng. Do predictor K trong draft v2 Section 6.5 có thể kém cho batch, implementation theo hướng T6 kiểm tra chính xác J của batch trên toàn bộ tập optimization và tập acceptance độc lập. Chỉ nhận khi cả hai giảm, chia nhỏ batch bị từ chối và chặn single flip bị từ chối. Log lưu predicted/exact delta, số lần nhận/từ chối và Pearson khi đủ dữ liệu. Kết quả này chưa được đo trên 8B trong phiên phát triển.

Đây là **fake quantization**. Pipeline ghi weight dequantized vào Linear theo dtype model. Objective lattice tính FP32, còn forward BF16 có sai số làm tròn. Log theo layer ghi chênh lệch weight khi write-back và J trên weight đã làm tròn. Không có kernel W3 packed hoặc phép đo giảm VRAM/latency inference. AWQ scaling được hấp thụ vào effective weight như source, chưa fold vào norm.

## Protocol mặc định

- Seed 42. C4 train 128 × 2048. Optimization dùng sequence 0–63, acceptance dùng 64–79. Q lấy tối đa 256 query/sequence và 32 query cho covariance. K dùng cùng positions, 32 cho moments. AWQ/CLC dùng toàn bộ 128 sequence.
- Q dùng một entropy stratum, damping 0.01, batch 64→512, row cap 4, refresh 10, tối đa 200 vòng, patience 8. K dùng batch 16→64, row cap 1, refresh 5, tối đa 200 vòng, patience 8.
- Mỗi base có các arm base, CLC-q, CLC-qk, CLC-all, Q, QK và CLC-all-buts-QK + QK. CLC dùng James–Stein, knee tolerance 0, budget 5%. CLC không chồng lên projection đang được Q/K correction.
- WikiText-2 test dùng 8 × 2048 cho attention diagnostics với seed+1. PPL dùng toàn bộ test ở context/stride 2048 và 8192, đếm đúng các next-token target sau shift và mask. Một target cuối có thể làm input dài hơn context một token. Cả hai context dự đoán cùng tập target.
- Zero-shot lm-eval gồm ARC-Easy, ARC-Challenge, HellaSwag, PIQA, WinoGrande. Báo acc cho ARC-Easy/PIQA/WinoGrande, acc_norm cho ARC-Challenge/HellaSwag và trung bình năm metric. Accuracy trong bảng tính theo phần trăm. Không dùng held-out test để chọn flip. Một seed chưa đủ kết luận ý nghĩa thống kê.

## Kết quả và tiếp tục

Kết quả ở `results/llama31_8b_w3g128/`. Mỗi `seed*/arm` có config, log, layers, summary và raw lm-eval khi hoàn tất. `summary.csv` và `summary.md` được cập nhật sau mỗi arm. NA biểu thị metric chưa có. Log ghi riêng Q/K, diagnostics trước/sau Q/sau K, flip, thời gian và peak allocated GPU memory trong correction. Summary lưu thông tin môi trường và commit.

Chạy lại cùng lệnh sẽ bỏ qua arm hoàn tất có config và commit khớp. Arm dở dang được chạy lại từ đầu với model gốc. Nếu config xung đột, driver yêu cầu output root mới. Không có checkpoint giữa layer và không lưu model nặng mặc định. Driver trả mã lỗi nếu còn arm thất bại hoặc thiếu metric.
