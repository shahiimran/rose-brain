# Rose Brain — Rose-এর নিজের model বানানো

Rose-কে ভাবো একটা ছাত্র। এই folder-এ আছে:
- **খাতা** (`rose_dataset.jsonl`) — Rose-এর 211টা lesson থেকে বানানো
  1,539টা প্রশ্ন-উত্তর জোড়া
- **পড়ানোর ব্যবস্থা** (`rose_finetune.ipynb`) — free GPU-তে এক বাটনে training
- **মাথা** (`rose.gguf`) — training শেষে পাওয়া file, এটাই Rose-এর নিজের brain

## ধাপে ধাপে (তুমি নিজে করবে, ~১০ মিনিট কাজ + ১–২ ঘণ্টা অপেক্ষা)

### 1. Colab খোলো
- Browser-এ যাও: https://colab.research.google.com
- Google account দিয়ে login করো
- **File → Upload notebook** → `rose_finetune.ipynb` file-টা দাও

### 2. GPU চালু করো
- উপরে **Runtime → Change runtime type**
- **GPU (T4)** বেছে নাও, Save

### 3. Run all
- **Runtime → Run all** চাপো
- মাঝখানে এক জায়গায় file চাইবে — `rose_dataset.jsonl` upload করো
- Training চলবে ১–২ ঘণ্টা। Tab বন্ধ করো না, phone/computer জাগিয়ে রাখো
- শেষে Rose-এর test উত্তর দেখাবে, তারপর `rose.gguf` download হবে

### 4. Phone-এ Rose চালাও (Termux)
Download করা file-এর নাম `rose.gguf` করে phone-এ রাখো, তারপর Termux-এ:

```bash
pkg install llama-cpp
# file ta Termux home e ano (Downloads theke)
cp ~/storage/downloads/rose.gguf ~/rose.gguf
llama-cli -m ~/rose.gguf -p "Tumi ke?" -n 100
```

Chat mode-এ কথা বলতে:

```bash
llama-cli -m ~/rose.gguf --conversation
```

Rose-এর নিজের server (dashboard-এর জন্য):

```bash
llama-server -m ~/rose.gguf --port 8080
```

## আবার খাতা বানাতে চাইলে
নতুন lesson যোগ হলে dataset আবার বানাও:

```bash
python build_dataset.py
```

## সত্যি কথা (honest limits)
- এটা শূন্য থেকে বানানো model না — Qwen2.5-1.5B open model-কে
  Rose-এর lesson দিয়ে **modify (fine-tune)** করা। License এটা allow করে,
  আর তৈরি file-টা পুরোপুরি তোমার — কেউ বন্ধ করতে পারবে না।
- 1.5B ছোট model: উত্তর মাঝে মাঝে দুর্বল/ভুল হতে পারে, বড় model-এর
  মতো বুদ্ধি আশা করো না। Dataset বড় আর ভালো হলে brain ভালো হবে।
- Training phone-এ হয় না (GPU লাগে), কিন্তু তৈরি model phone-এই চলে,
  internet ছাড়া।
- Free Colab মাঝে মাঝে disconnect হতে পারে — হলে আবার Run all দাও।
- Kaggle-এও হয়: `train.py` file-টা Kaggle notebook-এ GPU চালু করে run করো।
