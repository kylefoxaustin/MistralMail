import json
import glob
import os
import random

print("=" * 60)
print("Preparing MistralMail v2 Enhanced Training Data")
print("=" * 60)

training_data = []
stats = {}

# 1. Load original email training data (91MB worth!)
email_file = "emails/personal_style_train.jsonl"
if os.path.exists(email_file):
    with open(email_file, 'r') as f:
        count = 0
        for line in f:
            if count >= 50000:  # Limit to balance with new data
                break
            try:
                data = json.loads(line)
                text = data.get('text', data.get('content', str(data)))
                training_data.append({"text": f"[EMAIL]\n{text}\n[END_EMAIL]"})
                count += 1
            except:
                continue
    stats['emails'] = count
    print(f"✓ Loaded {count:,} emails")

# 2. Add ALL video transcripts (weight them 3x since fewer)
transcript_files = glob.glob("transcripts/*.txt")
stats['transcripts'] = 0
for file_path in transcript_files:
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        if len(content) > 100:
            # Triple weight transcripts since they're more recent
            for _ in range(3):
                training_data.append({
                    "text": f"[SPOKEN]\n{content}\n[END_SPOKEN]"
                })
            stats['transcripts'] += 1
print(f"✓ Added {stats['transcripts']} transcripts (3x weighted)")

# 3. Add ALL blogs (weight them 2x)
blog_files = glob.glob("blogs/*")
stats['blogs'] = 0
for file_path in blog_files:
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            if len(content) > 100:
                # Double weight blogs
                for _ in range(2):
                    training_data.append({
                        "text": f"[BLOG]\n{content}\n[END_BLOG]"
                    })
                stats['blogs'] += 1
    except:
        continue
print(f"✓ Added {stats['blogs']} blogs (2x weighted)")

# Shuffle for better training
random.shuffle(training_data)

# Save the enhanced dataset
output_file = "mistral_v2_training.jsonl"
with open(output_file, 'w') as f:
    for item in training_data:
        f.write(json.dumps({"text": item["text"]}) + '\n')

print(f"\n" + "=" * 60)
print(f"✅ Created {output_file}")
print(f"Total training examples: {len(training_data):,}")
print("\nBreakdown:")
print(f"  - Original emails: {stats['emails']:,}")
print(f"  - Transcripts: {stats['transcripts']} files (x3 = {stats['transcripts']*3} examples)")
print(f"  - Blogs: {stats['blogs']} files (x2 = {stats['blogs']*2} examples)")
print(f"\nThis gives more weight to your recent voice and writing!")
print("=" * 60)
