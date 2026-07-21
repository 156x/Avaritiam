"""
train_kaggle.py — QLoRA SFT with Unsloth. Paste into a Kaggle GPU notebook
(T4 x2 or P100, 16GB) or run locally on a suitable GPU.

Consumes data/train.jsonl (chat-triplet format from compile.py) and trains a
LoRA adapter on top of a 4-bit base model. Pushes the adapter to the Hugging
Face Hub so a killed Kaggle session costs minutes, not a run.

Kaggle setup cell (run once at top of notebook):
    !pip install -q "unsloth[kaggle-new]" "trl<0.9" "transformers>=4.43" \
        "datasets" "huggingface_hub"
    from huggingface_hub import login; login(token="hf_...")   # or use secrets

Environment knobs (all optional):
    BASE_MODEL   default unsloth/Qwen2.5-7B-Instruct-bnb-4bit  (ungated!)
    HF_REPO      where to push the adapter, e.g. yourorg/style-engine-lora
    MAX_SEQ_LEN  default 2048
    EPOCHS       default 2
    LORA_R       default 16
    LORA_ALPHA   default 32
    NATIVE_TAG   (informational) which native-upweight/persona mix this is
"""

import os

MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", 2048))
BASE_MODEL = os.environ.get(
    "BASE_MODEL", "unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
HF_REPO = os.environ.get("HF_REPO", "")            # "" -> save locally only
EPOCHS = float(os.environ.get("EPOCHS", 2))
LORA_R = int(os.environ.get("LORA_R", 16))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", 32))
TRAIN_FILE = os.environ.get("TRAIN_FILE", "data/train.jsonl")
OUT_DIR = os.environ.get("OUT_DIR", "outputs/style-lora")


def main():
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template
    from datasets import load_dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments
    import torch

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,               # auto (bf16 where supported)
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=7,
    )

    # our JSONL already uses the OpenAI-style "messages" schema
    tokenizer = get_chat_template(tokenizer, chat_template="chatml")

    def fmt(examples):
        texts = [
            tokenizer.apply_chat_template(m, tokenize=False,
                                          add_generation_prompt=False)
            for m in examples["messages"]
        ]
        return {"text": texts}

    ds = load_dataset("json", data_files=TRAIN_FILE, split="train")
    ds = ds.map(fmt, batched=True, remove_columns=ds.column_names)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_ratio=0.05,
            num_train_epochs=EPOCHS,
            learning_rate=2e-4,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=10,
            save_steps=200,                # checkpoint often
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=7,
            output_dir=OUT_DIR,
            report_to="none",
        ),
    )

    trainer.train()

    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(f"[ok] adapter saved to {OUT_DIR}")

    if HF_REPO:
        model.push_to_hub(HF_REPO)
        tokenizer.push_to_hub(HF_REPO)
        print(f"[ok] pushed to https://huggingface.co/{HF_REPO}")


if __name__ == "__main__":
    main()
