# tokenizers_train.py
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import BertProcessing

paths = ["data/dataset.txt"]

# Use ByteLevel BPE (like GPT style)
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=5000, special_tokens=["<pad>", "<s>", "</s>", "<unk>", "<mask>"])
tokenizer.train(files=paths, trainer=trainer)

# Post-processing for generation (optional)
tokenizer.post_processor = BertProcessing(("</s>", tokenizer.token_to_id("</s>")), ("<s>", tokenizer.token_to_id("<s>")))

tokenizer.save("tokenizer.json")
print("Saved tokenizer.json (vocab size):", tokenizer.get_vocab_size())