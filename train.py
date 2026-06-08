import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from gpt2_scratch import GPT2LMHeadModelScratch

def main():
    print("Setting up PyTorch CPU threads")
    # Utilize our 64-core EPYC CPU effectively
    torch.set_num_threads(16)
    print(f"PyTorch using {torch.get_num_threads()} threads")

    print("Loading tokenizer and model")
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # GPT2 tokenizer does not have a pad token by default, set it to EOS token
    tokenizer.pad_token = tokenizer.eos_token
    
    model = GPT2LMHeadModelScratch.from_pretrained(model_name)
    model.config.pad_token_id = model.config.eos_token_id

    print("Loading data")
    dataset = load_dataset(
        "json",
        data_files={
            "train": "data/train.jsonl",
            "validation": "data/val.jsonl"
        }
    )

    print("Tokenizing dataset")
    def tokenize_function(examples):
        # Truncate to 128 for fast CPU training
        return tokenizer(examples["text"], truncation=True, max_length=128)

    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing"
    )

    print("Setting up data collator")
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    print("Setting up Training Arguments")
    training_args = TrainingArguments(
        output_dir="./fin_drafter",
        num_train_epochs=1,
        max_steps=200,  # Fast training on CPU
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=1e-4,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=100,
        save_steps=200,
        save_total_limit=1,
        use_cpu=True,
        report_to="none"  # Disable external logging
    )

    print("Initializing Trainer")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=data_collator,
    )

    print("Starting fine-tuning")
    trainer.train()

    print("Saving fine-tuned model and tokenizer")
    trainer.save_model("./fin_drafter")
    tokenizer.save_pretrained("./fin_drafter")
    print("Fine-tuning completed successfully!")

if __name__ == "__main__":
    main()
