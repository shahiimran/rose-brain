#!/usr/bin/env python3
"""Rose Brain — LoRA fine-tune Qwen2.5-1.5B-Instruct on rose_dataset.jsonl.

Run on a GPU machine (free Colab/Kaggle, or any local NVIDIA GPU):
    pip install unsloth
    python train.py

Output: rose-q4_k_m.gguf  (Rose's own model file, ~1 GB)
Then copy it to the phone and run with llama.cpp in Termux (see README).
"""
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

MODEL = "unsloth/Qwen2.5-1.5B-Instruct"
MAX_SEQ = 2048
DATASET = "rose_dataset.jsonl"
OUTPUT_GGUF = "rose-q4_k_m.gguf"


def main():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL,
        max_seq_length=MAX_SEQ,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    dataset = load_dataset("json", data_files=DATASET, split="train")
    # Repeat the first 26 identity seed pairs so Rose learns who she is.
    seed = dataset.select(range(min(26, len(dataset))))
    from datasets import concatenate_datasets
    dataset = concatenate_datasets([dataset] + [seed] * 8).shuffle(seed=3407)
    print(f"Training pairs: {len(dataset)}")

    def to_text(row):
        return {"text": tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=False)}

    dataset = dataset.map(to_text, remove_columns=dataset.column_names)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_train_epochs=2,
            learning_rate=2e-4,
            logging_steps=10,
            output_dir="rose-training-output",
            optim="adamw_8bit",
            seed=3407,
            report_to=[],
        ),
    )
    trainer.train()

    # Quick test chat before exporting.
    FastLanguageModel.for_inference(model)
    messages = [{"role": "user", "content": "Tumi ke?"}]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt").to("cuda")
    out = model.generate(input_ids=inputs, max_new_tokens=80,
                         temperature=0.7)
    print("ROSE TEST:", tokenizer.decode(out[0][inputs.shape[1]:],
                                         skip_special_tokens=True))

    # Export Rose's own model file (GGUF, phone-friendly size).
    model.save_pretrained_gguf("rose-gguf", tokenizer,
                               quantization_method="q4_k_m")
    print("Done. GGUF file is in ./rose-gguf/ — download it, "
          "rename to rose.gguf, copy to phone (see README).")


if __name__ == "__main__":
    main()
