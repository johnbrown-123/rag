"""Download PRODUCTION SCALE data (170MB+) for the challenge."""
import json
import csv
import shutil
import hashlib
import random
import os
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

def setup_data():
    # 1. Setup Directories
    output_dir = Path("data/corpus")
    qna_dir = Path("data/qna")
    
    if output_dir.exists():
        shutil.rmtree(output_dir)
    if qna_dir.exists():
        shutil.rmtree(qna_dir)
        
    output_dir.mkdir(parents=True, exist_ok=True)
    qna_dir.mkdir(parents=True, exist_ok=True)

    # 2. Download Full SQuAD Dataset (Text & Markdown Source)
    print("Downloading FULL SQuAD dataset (Training set)...")
    # 'train' split has ~87k examples. This provides ample text.
    dataset = load_dataset("squad", split="train") 
    
    qna_train = []
    qna_dev = []
    saved_contexts = {}
    
    print("Generating Text and Markdown Corpus (~120MB)...")
    
    # We will use the first 5000 for QnA to keep training reasonable,
    # but index ALL distinct contexts to hit the storage requirement.
    
    current_txt_size = 0
    current_md_size = 0
    target_txt_size = 100 * 1024 * 1024  # 100 MB
    target_md_size = 20 * 1024 * 1024    # 20 MB
    
    iterator = iter(dataset)
    
    with tqdm(total=target_txt_size + target_md_size, unit='B', unit_scale=True, desc="Storage") as pbar:
        while current_txt_size < target_txt_size or current_md_size < target_md_size:
            try:
                item = next(iterator)
            except StopIteration:
                break # Run out of data (unlikely with SQuAD)

            title = item['title'].replace('/', '_')
            context = item['context']
            context_hash = hashlib.md5(context.encode('utf-8')).hexdigest()
            
            # Skip duplicates
            if context_hash in saved_contexts:
                continue
            
            # Decide format: Text or Markdown?
            # Fill Markdown bucket first if empty, else Text
            is_markdown = (current_md_size < target_md_size) and (random.random() < 0.3)
            
            if is_markdown:
                file_name = f"doc_{len(saved_contexts):05d}_{title}.md"
                content = f"# {title}\n\n## Overview\n{context}\n\n## Details\nGenerated for HRS Challenge."
                current_md_size += len(content.encode('utf-8'))
            else:
                file_name = f"wiki_{len(saved_contexts):05d}_{title}.txt"
                content = context
                current_txt_size += len(content.encode('utf-8'))
            
            # Write File
            with open(output_dir / file_name, 'w', encoding='utf-8') as f:
                f.write(content)
            
            saved_contexts[context_hash] = file_name
            pbar.update(len(content.encode('utf-8')))

            # 3. Create QnA Pairs (Only for the first 500 items to keep fine-tuning fast)
            # We don't need 80k QA pairs for this challenge, just enough to learn the task.
            if len(qna_train) + len(qna_dev) < 500:
                qna_entry = {
                    "question_id": item['id'],
                    "question": item['question'],
                    "answer": item['answers']['text'][0],
                    "citations": [{"file": str(Path("data/corpus") / file_name)}],
                    "type": "factoid",
                    "metadata": {"topic": title}
                }
                
                if len(qna_train) < 400:
                    qna_train.append(qna_entry)
                else:
                    qna_dev.append(qna_entry)

    # Save QnA splits
    with open(qna_dir / "train.json", 'w') as f:
        json.dump(qna_train, f, indent=2)
    with open(qna_dir / "dev.json", 'w') as f:
        json.dump(qna_dev, f, indent=2)

    # 4. Generate Large CSVs (~50MB)
    print("\nGenerating Large Financial CSVs (~50MB)...")
    
    # We need roughly 50MB. A row "Sales,500000,200000,300000,50" is ~40 bytes.
    # 50MB / 40 bytes ~= 1.25 million rows.
    # We'll split this into 5 files of 250k rows each.
    
    departments = ["Sales", "Engineering", "Marketing", "HR", "Operations", "R&D", "Support", "Legal"]
    
    for file_idx in range(5):
        csv_name = f"financials_large_{file_idx}.csv"
        rows_to_generate = 250_000
        
        print(f"  Writing {csv_name} ({rows_to_generate} rows)...")
        
        with open(output_dir / csv_name, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Department", "Revenue", "Cost", "Profit", "Employees", "Year", "Quarter"])
            
            # Batch write for speed
            batch_size = 1000
            rows = []
            for _ in range(rows_to_generate):
                dept = random.choice(departments)
                rev = random.randint(10000, 1000000)
                cost = random.randint(5000, 800000)
                profit = rev - cost
                emps = random.randint(5, 500)
                year = random.randint(2015, 2025)
                qtr = random.choice(["Q1", "Q2", "Q3", "Q4"])
                
                rows.append([dept, rev, cost, profit, emps, year, qtr])
                
                if len(rows) >= batch_size:
                    writer.writerows(rows)
                    rows = []
            if rows:
                writer.writerows(rows)

    # Summary
    total_size = sum(f.stat().st_size for f in output_dir.glob('**/*') if f.is_file()) / (1024*1024)
    print(f"\nDone! Total Corpus Size: {total_size:.2f} MB")
    print(f"Location: {output_dir}")

if __name__ == "__main__":
    setup_data()