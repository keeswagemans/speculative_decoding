import os
import urllib.request
import json
import random

def prepare_data():
    os.makedirs("data", exist_ok=True)
    
    url = "https://huggingface.co/datasets/KrossKinetic/Bloomberg_Financial_News/resolve/main/Bloomberg_Financial_News.json"
    print(f"Downloading dataset from: {url}")
    
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    
    # We will read in chunks and parse.
    # We want to collect about 12,000 valid articles.
    target_count = 12000
    articles = []
    
    buffer = ""
    parsed_count = 0
    failed_count = 0
    
    # Open the URL and read chunks
    with urllib.request.urlopen(req) as response:
        chunk_size = 1024 * 1024 * 5 # 5MB chunks
        while len(articles) < target_count:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            
            buffer += chunk.decode('utf-8', errors='ignore')
            
            # Split by the separator
            parts = buffer.split("\n }\n\n {\n")
            
            # Keep the last part in buffer because it might be incomplete
            buffer = parts[-1]
            
            # Parse completed parts
            for idx, part in enumerate(parts[:-1]):
                if len(articles) >= target_count:
                    break
                
                # Reconstruct a valid json object string
                if parsed_count == 0:
                    # The very first object starts with '{'
                    json_str = part + "\n }"
                else:
                    json_str = "{\n" + part + "\n }"
                
                parsed_count += 1
                
                try:
                    obj = json.loads(json_str)
                    headline = obj.get("Headline", "").strip()
                    article_text = obj.get("Article", "").strip()
                    
                    if headline and article_text:
                        # Format the training text
                        formatted_text = f"Headline: {headline}\n\nArticle:\n{article_text}"
                        articles.append({"text": formatted_text})
                except Exception as e:
                    failed_count += 1
                    # Log failure silently or count it
                    pass
            
            print(f"Downloaded and parsed {len(articles)}/{target_count} articles (failed: {failed_count})")
            
    print(f"Total articles extracted: {len(articles)}")
    print(f"Total parsing failures skipped: {failed_count}")
    
    # Shuffle dataset
    random.seed(42)
    random.shuffle(articles)
    
    # Split train/val
    split_idx = int(len(articles) * 0.9)
    train_data = articles[:split_idx]
    val_data = articles[split_idx:]
    
    print(f"Saving {len(train_data)} train samples and {len(val_data)} validation samples")
    
    # Write train
    with open("data/train.jsonl", "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item) + "\n")
            
    # Write val
    with open("data/val.jsonl", "w", encoding="utf-8") as f:
        for item in val_data:
            f.write(json.dumps(item) + "\n")
            
    print("Data preparation complete! Files saved to data/train.jsonl and data/val.jsonl.")

if __name__ == "__main__":
    prepare_data()
