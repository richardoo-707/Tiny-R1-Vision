# Tiny-R1-Vision: 推理-训练解耦的分布式多模态系统

基于 Ray + vLLM + PyTorch 的分布式多模态 GRPO 训练系统。

## 架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         main.py (Controller)                    │
│  1. 读取图片路径                                                  │
│  2. inference.extract_features.remote(paths) -> vis_ref         │
│  3. inference.generate_rollouts.remote(prompts, paths) -> texts │
│  4. training.train_step.remote(vis_ref, texts, rewards)         │
└─────────────────────────────────────────────────────────────────┘
         │                                    │
         ▼                                    ▼
┌─────────────────────┐           ┌─────────────────────────────┐
│  GPU 1: Inference   │           │      GPU 0: Training        │
│  ─────────────────  │           │      ────────────────       │
│  • vLLM (AWQ)       │           │  • QLoRA Base Model (NF4)   │
│    - 高速多模态生成   │  Object   │  • MultimodalProjector      │
│    - GRPO n=8 采样  │  Store    │    - 1024 -> 4096           │
│  • CLIPVisionModel  │ ───────►  │  • _stitch_embeddings       │
│    - 提取 (B,576,   │  vis_ref  │    - 在 <image> 处拼接      │
│      1024) 特征     │           │  • LoRA 梯度计算            │
└─────────────────────┘           └─────────────────────────────┘
```

## 核心设计

### GPU 1: InferenceActor

**双模块设计**：既能用 vLLM 高速生成，又能单独提取视觉特征给 GPU 0。

- **vLLM**：`quantization="awq"`, `gpu_memory_utilization=0.6`（为 CLIP 预留显存）
- **CLIPVisionModel**：提取 `last_hidden_state` (B, 576, 1024)

**方法**：
- `extract_features(image_paths)`: 返回 `.detach().cpu()` 的 Tensor，存入 Ray Object Store
- `generate_rollouts(prompts, image_paths, n=8)`: vLLM 多模态采样

### GPU 0: TrainingActor

**手动拼接 Embedding**：接收 GPU 1 的视觉特征，在 `<image>` token 位置插入。

- **QLoRA (NF4)**：4bit 量化基座模型
- **MultimodalProjector**：两层 MLP (1024 -> 4096)，阶段二冻结
- **`_stitch_embeddings(input_ids, visual_embeds)`**：核心拼接算法

**拼接算法**：
```
原序列: [text_before] [<image>] [text_after]
新序列: [text_before] [576 visual tokens] [text_after]
长度变化: new_len = old_len - 1 + 576
```

## 文件结构

| 文件 | 说明 |
|------|------|
| `inference_actor.py` | GPU 1: vLLM + CLIP |
| `training_actor.py` | GPU 0: QLoRA + Projector + 拼接 |
| `main.py` | Controller: 编排数据流 |

## 使用

### 安装

```bash
pip install -r requirements.txt
```

### 训练

```bash
# 基本训练
python main.py --mode train --data_path /path/to/data.json --num_epochs 3

# 指定参数
python main.py --mode train \
    --data_path /path/to/data.json \
    --max_samples 100 \
    --num_epochs 5 \
    --grpo_n 8 \
    --save_dir ./checkpoints \
    --projector_path /path/to/projector.pt
```

### 推理

```bash
python main.py --mode inference \
    --prompts "<image>\nUSER: What is in this image?\nASSISTANT:" \
    --image_paths /path/to/image.jpg \
    --n 1
```

## 数据格式

```json
[
  {
    "image_path": "/path/to/image1.png",
    "question": "What is 2 + 3?",
    "answer": "5"
  },
  {
    "image_path": "/path/to/image2.png",
    "question": "Describe this image.",
    "answer": "A cat sitting on a sofa."
  }
]
```

## 技术要点

### 显存优化
- GPU 1: vLLM `gpu_memory_utilization=0.6`，为 CLIP 预留 40% 显存
- GPU 0: `_stitch_embeddings` 计算完后立即释放中间变量

### _stitch_embeddings 拼接逻辑

```python
# 1. 将 visual_embeds 从 CPU 转入 GPU 0，转为 bfloat16
visual_embeds = visual_embeds_cpu.to(device, dtype=torch.bfloat16)

# 2. 通过 Projector 映射到 LLM 维度
visual_embeds = self.projector(visual_embeds)  # (B, 576, 4096)

# 3. 获取文本 Embedding
text_embeds = model.get_input_embeddings()(input_ids)

# 4. 找到 <image> 位置，拼接
# [text_before] + [visual_embeds] + [text_after]
```

### GRPO 训练

- 每个 prompt 生成 n=8 个候选
- 组内标准化 reward → advantage
- Loss = -advantage * log_prob
- 梯度累积后更新 LoRA

## 注意事项

1. **`<image>` token**：从 tokenizer 动态获取，避免硬编码
2. **序列长度变化**：拼接后 `new_len = old_len - 1 + 576`
3. **Batch 处理**：当前假设每条数据只有一张图
4. **显存监控**：建议使用 `nvidia-smi` 监控两张卡的显存使用
