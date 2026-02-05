"""
TrainingActor: 部署在 GPU 0，原生 PyTorch 训练。
- 接收 GPU 1 传来的 CLIP 特征 (B, 576, 1024)。
- 通过 MultimodalProjector 映射到 LLM 维度 (4096)。
- 核心方法 _stitch_embeddings：在 <image> 占位符位置拼接视觉特征。
- 使用 QLoRA (NF4) 计算梯度并更新 LoRA 参数。
"""

import os
from typing import List, Tuple, Optional, Dict, Any

import ray
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


def _get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class MultimodalProjector(nn.Module):
    """
    两层 MLP：将 CLIP 视觉维度 (1024) 映射到 LLM 维度 (4096)。
    结构：Linear(1024, 4096) -> GELU -> Linear(4096, 4096)
    """

    def __init__(self, clip_hidden_size: int = 1024, llm_hidden_size: int = 4096):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(clip_hidden_size, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, num_patches, 1024) -> (B, num_patches, 4096)
        return self.mlp(x)


# LLaVA 默认的 IMAGE_TOKEN_INDEX（可从 tokenizer 动态获取）
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_TOKEN_INDEX = -200  # 占位值，实际从 tokenizer 获取


@ray.remote(num_gpus=1)
class TrainingActor:
    """
    GPU 0：原生 PyTorch 训练端。
    - 加载 QLoRA 基座模型 (NF4 量化)。
    - MultimodalProjector 映射视觉特征到 LLM 维度。
    - _stitch_embeddings 在 <image> 位置拼接视觉 Embedding。
    - train_step 计算 GRPO Loss 并更新 LoRA。
    """

    def __init__(
        self,
        base_model_name: str = "meta-llama/Llama-2-7b-hf",
        projector_path: Optional[str] = None,
        clip_hidden_size: int = 1024,
        llm_hidden_size: int = 4096,
        lora_r: int = 64,
        lora_alpha: int = 128,
        lora_dropout: float = 0.05,
        freeze_projector: bool = True,
        image_token: str = "<image>",
    ):
        self._device = _get_device()
        self.image_token = image_token
        self.freeze_projector = freeze_projector

        # NF4 量化配置
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name, trust_remote_code=True
        )
        # 添加 <image> token 并获取其 ID
        if image_token not in self.tokenizer.get_vocab():
            self.tokenizer.add_special_tokens({"additional_special_tokens": [image_token]})
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(image_token)

        # 基座模型 (NF4 量化)
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        self.base_model.resize_token_embeddings(len(self.tokenizer))

        # LoRA
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.base_model, lora_config)

        # 获取实际的 LLM hidden size
        actual_llm_hidden = self.base_model.config.hidden_size
        if llm_hidden_size != actual_llm_hidden:
            print(f"注意：llm_hidden_size 从 {llm_hidden_size} 调整为实际值 {actual_llm_hidden}")
            llm_hidden_size = actual_llm_hidden

        # MultimodalProjector
        self.projector = MultimodalProjector(clip_hidden_size, llm_hidden_size)
        self.projector.to(self._device)

        # 加载预训练 Projector 权重（如有）
        if projector_path and os.path.isfile(projector_path):
            state_dict = torch.load(projector_path, map_location=self._device)
            self.projector.load_state_dict(state_dict, strict=False)
            print(f"Loaded projector from {projector_path}")

        # 阶段二：冻结 Projector
        if freeze_projector:
            self.projector.requires_grad_(False)
            self.projector.eval()
        else:
            self.projector.train()

        self.llm_hidden_size = llm_hidden_size
        self.clip_hidden_size = clip_hidden_size

        # 优化器：只优化 LoRA 参数（Projector 冻结时）
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not freeze_projector:
            trainable_params += list(self.projector.parameters())
        self.optimizer = torch.optim.AdamW(trainable_params, lr=2e-5, weight_decay=0.01)

    # -------------------------------------------------------------------------
    # 核心方法：_stitch_embeddings (手动拼接 Embedding)
    # -------------------------------------------------------------------------
    def _stitch_embeddings(
        self,
        input_ids: torch.Tensor,
        visual_embeds_cpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        核心拼接算法：在 <image> token 位置插入投影后的视觉 Embedding。

        Args:
            input_ids: (B, seq_len) 包含 <image> token 的 input_ids
            visual_embeds_cpu: (B, 576, 1024) 来自 GPU 1 的 CLIP 特征（CPU Tensor）

        Returns:
            new_inputs_embeds: (B, new_seq_len, hidden_size) 拼接后的 Embedding
            new_attention_mask: (B, new_seq_len) 对应的 attention mask

        Note:
            原 <image> token 只是单个占位符，拼接后序列长度变为：
            new_seq_len = old_seq_len - 1 + num_patches (576)
        """
        batch_size = input_ids.size(0)
        device = self._device
        dtype = torch.bfloat16

        # Step 1: 将视觉特征转入 GPU 0，转为 bfloat16
        visual_embeds = visual_embeds_cpu.to(device, dtype=dtype)

        # Step 2: 通过 Projector 映射到 LLM 维度 (B, 576, 4096)
        if self.freeze_projector:
            with torch.no_grad():
                visual_embeds = self.projector(visual_embeds)
        else:
            visual_embeds = self.projector(visual_embeds)

        num_patches = visual_embeds.size(1)  # 576

        # Step 3: 获取文本 Embedding
        text_embeds = self.model.get_input_embeddings()(input_ids)  # (B, seq_len, H)

        # Step 4: 逐样本拼接
        new_embeds_list = []
        new_lengths = []

        for b in range(batch_size):
            ids = input_ids[b]  # (seq_len,)
            txt_emb = text_embeds[b]  # (seq_len, H)
            vis_emb = visual_embeds[b]  # (576, H)

            # 找到 <image> token 的位置
            image_positions = (ids == self.image_token_id).nonzero(as_tuple=True)[0]

            if len(image_positions) == 0:
                # 没有 <image> token，直接使用文本 Embedding
                new_embeds_list.append(txt_emb)
                new_lengths.append(txt_emb.size(0))
            else:
                # 取第一个 <image> 位置（假设每条数据只有一张图）
                img_pos = image_positions[0].item()

                # 拼接：[text_before] + [visual] + [text_after]
                # text_before: 0 ~ img_pos-1 (不含 <image>)
                # text_after: img_pos+1 ~ end (跳过 <image>)
                text_before = txt_emb[:img_pos]  # (img_pos, H)
                text_after = txt_emb[img_pos + 1:]  # (seq_len - img_pos - 1, H)

                # 拼接
                stitched = torch.cat([text_before, vis_emb, text_after], dim=0)
                new_embeds_list.append(stitched)
                new_lengths.append(stitched.size(0))

        # Step 5: Padding 到相同长度
        max_len = max(new_lengths)
        hidden_size = self.llm_hidden_size

        new_inputs_embeds = torch.zeros(
            batch_size, max_len, hidden_size, device=device, dtype=dtype
        )
        new_attention_mask = torch.zeros(
            batch_size, max_len, device=device, dtype=torch.long
        )

        for b, (emb, length) in enumerate(zip(new_embeds_list, new_lengths)):
            new_inputs_embeds[b, :length] = emb
            new_attention_mask[b, :length] = 1

        # 显存优化：释放中间变量
        del visual_embeds, text_embeds, new_embeds_list
        torch.cuda.empty_cache()

        return new_inputs_embeds, new_attention_mask

    # -------------------------------------------------------------------------
    # 训练方法
    # -------------------------------------------------------------------------
    def train_step(
        self,
        visual_embeds_cpu: torch.Tensor,
        prompt_texts: List[str],
        response_texts: List[List[str]],
        rewards: List[List[float]],
        accumulation_steps: int = 4,
    ) -> Dict[str, float]:
        """
        GRPO 训练步骤。

        Args:
            visual_embeds_cpu: (B, 576, 1024) 来自 GPU 1 的 CLIP 特征
            prompt_texts: B 条 prompt 文本（含 <image>）
            response_texts: 每条 prompt 对应的 n 条生成结果
            rewards: 每条生成结果的奖励
            accumulation_steps: 梯度累积步数

        Returns:
            训练指标字典
        """
        self.model.train()
        self.optimizer.zero_grad()

        B = len(prompt_texts)
        total_loss = 0.0
        n_items = 0

        for b in range(B):
            prompt = prompt_texts[b]
            resp_list = response_texts[b]
            r_list = rewards[b]

            # 组内标准化 reward -> advantage
            r_tensor = torch.tensor(r_list, dtype=torch.float32, device=self._device)
            mu_g = r_tensor.mean()
            sigma_g = r_tensor.std()
            if sigma_g.item() < 1e-8:
                sigma_g = torch.ones_like(sigma_g)
            advantages = (r_tensor - mu_g) / (sigma_g + 1e-8)

            # 取该样本的视觉特征 (1, 576, 1024)
            vis_emb_b = visual_embeds_cpu[b:b+1]

            for resp, adv in zip(resp_list, advantages):
                # 拼接 prompt + response
                full_text = prompt + resp
                encoding = self.tokenizer(
                    full_text,
                    return_tensors="pt",
                    padding=False,
                    truncation=True,
                    max_length=2048,
                )
                input_ids = encoding["input_ids"].to(self._device)

                # 获取 prompt 长度（用于 label mask）
                prompt_encoding = self.tokenizer(
                    prompt, return_tensors="pt", padding=False, truncation=True
                )
                prompt_len = prompt_encoding["input_ids"].size(1)

                # 核心：_stitch_embeddings 拼接视觉特征
                inputs_embeds, attention_mask = self._stitch_embeddings(
                    input_ids, vis_emb_b
                )

                # 计算 prompt 在拼接后的实际长度（加上 576-1 个 token）
                # 找 prompt 中 <image> 数量
                prompt_ids = prompt_encoding["input_ids"][0]
                num_images = (prompt_ids == self.image_token_id).sum().item()
                new_prompt_len = prompt_len + num_images * (576 - 1)

                # Labels: prompt 部分设为 -100
                seq_len = inputs_embeds.size(1)
                labels = input_ids.clone()
                # 扩展 labels 到新长度
                new_labels = torch.full(
                    (1, seq_len), -100, dtype=torch.long, device=self._device
                )
                # response 部分的 label
                resp_encoding = self.tokenizer(
                    resp, return_tensors="pt", padding=False, truncation=True
                )
                resp_ids = resp_encoding["input_ids"][0]
                resp_len = len(resp_ids)
                if new_prompt_len + resp_len <= seq_len:
                    new_labels[0, new_prompt_len:new_prompt_len + resp_len] = resp_ids.to(self._device)

                # Forward
                outputs = self.model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    labels=None,
                )
                logits = outputs.logits

                # 计算 log_prob（仅 response 部分）
                shift_logits = logits[0, new_prompt_len - 1:-1]
                shift_labels = new_labels[0, new_prompt_len:]
                valid_mask = shift_labels != -100

                if valid_mask.sum() > 0:
                    log_probs = F.log_softmax(shift_logits, dim=-1)
                    valid_labels = shift_labels[valid_mask]
                    valid_log_probs = log_probs[valid_mask]
                    token_log_probs = valid_log_probs.gather(
                        1, valid_labels.unsqueeze(1)
                    ).squeeze(1)
                    log_prob = token_log_probs.sum()

                    # GRPO Loss: -advantage * log_prob
                    loss = -adv.detach() * log_prob / accumulation_steps
                    loss.backward()
                    total_loss += loss.item()
                    n_items += 1

        if n_items > 0:
            self.optimizer.step()

        return {"loss": total_loss / max(n_items, 1), "n_items": n_items}

    # -------------------------------------------------------------------------
    # 工具方法
    # -------------------------------------------------------------------------
    def get_state_dict(self) -> Dict[str, Any]:
        """返回 LoRA 与 Projector 的 state_dict。"""
        return {
            "lora": self.model.state_dict(),
            "projector": self.projector.state_dict(),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """加载 LoRA 与 Projector 权重。"""
        if "lora" in state_dict:
            self.model.load_state_dict(state_dict["lora"], strict=False)
        if "projector" in state_dict:
            self.projector.load_state_dict(state_dict["projector"], strict=False)

    def get_tokenizer(self):
        return self.tokenizer
