Virtual environment
python -m venv .venv

Virtual environment activate
.\.venv\Scripts\activate


pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
https://expo.dev/artifacts/eas/wSapktFSvoXNPBur9aefEh.apk
pip install tokenizers transformers datasets tqdm numpy

Project/
  data/
    dataset.txt
  tokenizers_train.py
  train.py
  model.py
  sample.py
  utils.py


Create data/dataset.txt — put many short sentences you use, plus some scraped simple English (you can paste). Example small content to begin: 

I am improving my English every day.
I like coding small projects.
Today I will learn about transformers.
The cat sat on the mat.
I want to become an AI engineer.
Practice makes perfect.
I build a tiny language model.
...


(Usually you want thousands of lines; for learning 1–10k lines is fine. We’ll train with what you have.)



python tokenizers_train.py
python train.py --data data/dataset.txt --epochs 5 --batch_size 8
python sample.py --checkpoint checkpoints/model_epoch5.pth --prompt "Today I will"
