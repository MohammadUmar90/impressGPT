import json
import random

input_file = "final_dataset/train.jsonl"
output_file = "final_dataset/train_cleaned.jsonl"

with open(input_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    data = json.loads(line)
    resp = data["response"]
    
    # Randomly remove or change the starting "Sun, " or "Yaar, sun." to add diversity
    if resp.startswith("Sun, "):
        choice = random.choice(["keep", "remove", "dekh", "bhai"])
        if choice == "remove":
            resp = resp[5:].capitalize()
        elif choice == "dekh":
            resp = "Dekh, " + resp[5:]
        elif choice == "bhai":
            resp = "Bhai, " + resp[5:]
    
    if "Yaar, sun. " in resp:
        resp = resp.replace("Yaar, sun. ", random.choice(["Yaar. ", "Dekh bhai, ", "Sun bhai, "]))
        
    if resp.startswith("Yaar, "):
        choice = random.choice(["keep", "remove", "dost"])
        if choice == "remove":
            resp = resp[6:].capitalize()
        elif choice == "dost":
            resp = "Dost, " + resp[6:]
            
    data["response"] = resp
    new_lines.append(json.dumps(data) + "\n")

with open(output_file, "w", encoding="utf-8") as f:
    f.writelines(new_lines)

print("Dataset cleaned and saved to train_cleaned.jsonl")