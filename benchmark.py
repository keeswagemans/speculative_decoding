import os
import time
import json
import torch
from transformers import AutoTokenizer
from gpt2_scratch import GPT2LMHeadModelScratch

# Set PyTorch threads to utilize the 64 CPU cores
torch.set_num_threads(64)

# Prompts for evaluation
FINANCIAL_PROMPTS = [
    "The Federal Reserve announced a change in interest rates which will affect",
    "Shares of Apple Inc. fell today after the company reported lower than expected",
    "Bloomberg reports that European markets opened lower as investors reacted to",
    "The price of crude oil reached its highest level in six months amid",
    "Gold prices surged as inflation concerns prompted investors to seek",
    "In the latest quarter, Wall Street analysts predicted that the firm's revenue would",
    "The mergers and acquisitions market showed signs of recovery as two major",
    "A new regulation in banking is set to increase capital requirements for",
    "Treasury yields dropped as global markets braced for economic reports on",
    "The consumer price index rose more than expected, suggesting that the central bank will"
]

GENERIC_PROMPTS = [
    "Once upon a time in a faraway land, there was a young boy who",
    "To make a delicious chocolate cake, you first need to combine the",
    "The solar system consists of eight planets orbiting around the sun, which is",
    "She looked out the window and saw that the rain had finally stopped, leaving",
    "Learning to play a musical instrument like the piano requires daily practice and",
    "The library was quiet, filled with the smell of old paper and the sound of",
    "A walk through the forest in early autumn reveals a beautiful tapestry of",
    "Modern technology has changed the way we communicate with each other, making",
    "He decided to take a weekend trip to the mountains to escape the",
    "The chef carefully prepared the ingredients for the evening menu, ensuring that"
]

def autoregressive_generation(target_model, input_ids, max_new_tokens):
    seq = input_ids.clone()
    n_init = seq.shape[1]
    
    start_time = time.time()
    while seq.shape[1] - n_init < max_new_tokens:
        with torch.no_grad():
            outputs = target_model(seq)
        next_token = torch.argmax(outputs.logits[0, -1, :]).unsqueeze(0).unsqueeze(0)
        seq = torch.cat([seq, next_token], dim=-1)
        
    elapsed = time.time() - start_time
    return seq, elapsed

def speculative_decoding(target_model, draft_model, input_ids, max_new_tokens, K=5):
    seq = input_ids.clone()
    n_init = seq.shape[1]
    target_passes = 0
    accepted_counts = []
    
    start_time = time.time()
    while seq.shape[1] - n_init < max_new_tokens:
        current_len = seq.shape[1]
        
        # 1. Draft model autoregressive generation for K steps
        draft_ids = []
        temp_seq = seq.clone()
        for _ in range(K):
            with torch.no_grad():
                outputs = draft_model(temp_seq)
            next_token = torch.argmax(outputs.logits[0, -1, :]).unsqueeze(0).unsqueeze(0)
            draft_ids.append(next_token.item())
            temp_seq = torch.cat([temp_seq, next_token], dim=-1)
            
        # 2. Target model forward pass
        combined_seq = torch.cat([seq, torch.tensor([draft_ids], device=seq.device)], dim=-1)
        with torch.no_grad():
            target_outputs = target_model(combined_seq)
        target_passes += 1
        
        # Slice logits corresponding to predictions for draft tokens + bonus token
        # Slice shape: (K + 1, vocab_size)
        slice_logits = target_outputs.logits[0, current_len - 1 : current_len + K, :]
        
        # 3. Verify draft tokens
        accepted_k = 0
        for j in range(K):
            draft_token = draft_ids[j]
            target_prediction = torch.argmax(slice_logits[j]).item()
            
            if draft_token == target_prediction:
                accepted_k += 1
            else:
                break
                
        # 4. Form prefix for the next step (add accepted tokens + correction token)
        correction_token = torch.argmax(slice_logits[accepted_k]).item()
        accepted_tokens_ids = draft_ids[:accepted_k]
        new_tokens = torch.tensor([accepted_tokens_ids + [correction_token]], device=seq.device)
        
        seq = torch.cat([seq, new_tokens], dim=-1)
        accepted_counts.append(accepted_k)
        
    elapsed = time.time() - start_time
    return seq, accepted_counts, target_passes, elapsed

def run_benchmark():
    print("Loading models")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    print("Loading Target Model (gpt2-large, 774M params)")
    target_model = GPT2LMHeadModelScratch.from_pretrained("gpt2-large")
    target_model.config.pad_token_id = target_model.config.eos_token_id
    target_model.eval()
    
    print("Loading Generic Draft Model (gpt2, 124M params)")
    generic_draft = GPT2LMHeadModelScratch.from_pretrained("gpt2")
    generic_draft.config.pad_token_id = generic_draft.config.eos_token_id
    generic_draft.eval()
    
    print("Loading Financial Draft Model (./fin_drafter)")
    financial_draft = GPT2LMHeadModelScratch.from_pretrained("./fin_drafter")
    financial_draft.config.pad_token_id = financial_draft.config.eos_token_id
    financial_draft.eval()
    
    K = 5
    max_new_tokens = 40
    
    results = {
        "financial": [],
        "generic": []
    }
    
    # Run helper
    def evaluate_prompts(prompts, category):
        print(f"\nEvaluating {category} prompts")
        category_results = []
        for idx, prompt in enumerate(prompts):
            print(f"  [{idx+1}/{len(prompts)}] Prompt: '{prompt[:45]}'")
            input_ids = tokenizer.encode(prompt, return_tensors="pt")
            
            # 1. Autoregressive (AR)
            _, time_ar = autoregressive_generation(target_model, input_ids, max_new_tokens)
            
            # 2. Generic Speculative (Gen Spec)
            _, accepted_gen, passes_gen, time_gen = speculative_decoding(
                target_model, generic_draft, input_ids, max_new_tokens, K=K
            )
            acc_rate_gen = sum(accepted_gen) / (len(accepted_gen) * K) if accepted_gen else 0
            
            # 3. Financial Speculative (Fin Spec)
            _, accepted_fin, passes_fin, time_fin = speculative_decoding(
                target_model, financial_draft, input_ids, max_new_tokens, K=K
            )
            acc_rate_fin = sum(accepted_fin) / (len(accepted_fin) * K) if accepted_fin else 0
            
            prompt_res = {
                "prompt": prompt,
                "ar_time": time_ar,
                "gen_spec_time": time_gen,
                "gen_spec_acc_rate": acc_rate_gen,
                "gen_spec_passes": passes_gen,
                "fin_spec_time": time_fin,
                "fin_spec_acc_rate": acc_rate_fin,
                "fin_spec_passes": passes_fin,
                "gen_speedup": time_ar / time_gen if time_gen > 0 else 0,
                "fin_speedup": time_ar / time_fin if time_fin > 0 else 0
            }
            category_results.append(prompt_res)
        return category_results

    results["financial"] = evaluate_prompts(FINANCIAL_PROMPTS, "financial")
    results["generic"] = evaluate_prompts(GENERIC_PROMPTS, "generic")
    
    # Write results to JSON
    os.makedirs("data", exist_ok=True)
    with open("data/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nBenchmark complete! Results saved to data/benchmark_results.json.")
    
    # Compute averages
    def get_averages(cat):
        acc_gen = sum(p["gen_spec_acc_rate"] for p in results[cat]) / len(results[cat])
        acc_fin = sum(p["fin_spec_acc_rate"] for p in results[cat]) / len(results[cat])
        speed_gen = sum(p["gen_speedup"] for p in results[cat]) / len(results[cat])
        speed_fin = sum(p["fin_speedup"] for p in results[cat]) / len(results[cat])
        return acc_gen, acc_fin, speed_gen, speed_fin
        
    fin_acc_gen, fin_acc_fin, fin_speed_gen, fin_speed_fin = get_averages("financial")
    gen_acc_gen, gen_acc_fin, gen_speed_gen, gen_speed_fin = get_averages("generic")
    
    # Print comparison table
    print("\n" + "="*70)
    print("                    BENCHMARK PERFORMANCE SUMMARY")
    print("="*70)
    print(f"{'Category':<15} | {'Drafter Model':<22} | {'Avg Acc. Rate':<14} | {'Avg Speedup':<12}")
    print("-"*70)
    print(f"{'Financial':<15} | {'Generic GPT-2 (124M)':<22} | {fin_acc_gen*100:>12.2f}% | {fin_speed_gen:>10.2f}x")
    print(f"{'Financial':<15} | {'Fin-Tuned GPT-2 (124M)':<22} | {fin_acc_fin*100:>12.2f}% | {fin_speed_fin:>10.2f}x")
    print("-"*70)
    print(f"{'Generic':<15} | {'Generic GPT-2 (124M)':<22} | {gen_acc_gen*100:>12.2f}% | {gen_speed_gen:>10.2f}x")
    print(f"{'Generic':<15} | {'Fin-Tuned GPT-2 (124M)':<22} | {gen_acc_fin*100:>12.2f}% | {gen_speed_fin:>10.2f}x")
    print("="*70)
    
if __name__ == "__main__":
    run_benchmark()
