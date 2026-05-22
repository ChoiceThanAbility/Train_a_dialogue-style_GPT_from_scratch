#!/usr/bin/env python3
# coding: utf-8

import torch
import torch.nn as nn
from tokenizers import ByteLevelBPETokenizer
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import os
import re
import time
import torch.nn.functional as F
import math
from tqdm import tqdm


MAX_SEQ_LEN = 512
VOCAB_SIZE = 8192
SPECIAL_TOKENS = ["<pad>", "<BOS>", "<EOS>", "<endoftxt>"]

# 1. Corpus
def load_raw_text(file_paths):
    """Load raw txt subtitle files directly and clean up useless content"""
    all_text = ""
    for file_path in file_paths:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        # Cleaning: remove consecutive empty lines and strange symbols
        text = re.sub(r'\n\s*\n', '\n', text)
        text = re.sub(r'^-\s*', '', text, flags=re.MULTILINE)
        all_text += text + "\n<endoftxt>\n"
    return all_text

print("Finding raw text...")
Subtitles_DIR = r".\03_Subtitles"
raw_files = []
for root, _, files in os.walk(Subtitles_DIR):
    for filename in files:
        raw_files.append(root + '\\' + filename )
print(f"Found {len(raw_files)} raw text...")
# Load and clean text
print("Loading raw text...")
full_corpus = load_raw_text(raw_files)
print(f"Total raw text length: {len(full_corpus)} characters")
print(f"Sample text:\n{full_corpus[300:500]}...")

print(len(full_corpus[300:500]))

# 2. Train BPE tokenizer
tokenizer = ByteLevelBPETokenizer()
tokenizer.train_from_iterator(
    [full_corpus],
    vocab_size=VOCAB_SIZE,
    min_frequency=2,
    special_tokens=SPECIAL_TOKENS
)
tokenizer.save_model("./", "subtitle_bpe")

print(tokenizer.get_vocab_size)

# 3. Build dataset
class SubtitleDataset(Dataset):
    def __init__(self, corpus, tokenizer, max_len=MAX_SEQ_LEN):
        self.tokenizer = tokenizer
        self.max_len = max_len
        # Encode the entire corpus
        self.tokens = tokenizer.encode(corpus).ids
    
    def __len__(self):
        return (len(self.tokens) - 1) // self.max_len
    
    def __getitem__(self, idx):
        start = idx * self.max_len
        end = start + self.max_len
        chunk = self.tokens[start:end]
        # Pad with <pad> (id=0) if length is insufficient
        if len(chunk) < self.max_len:
            chunk += [0] * (self.max_len - len(chunk))
        
        # Input x and label y, y is x shifted right by one position
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


# Split dataset
train_size = int(0.9 * len(full_corpus))
val_size = int(0.05 * len(full_corpus))
train_corpus = full_corpus[:train_size]
val_corpus = full_corpus[train_size:train_size+val_size]
test_corpus = full_corpus[train_size+val_size:]

train_dataset = SubtitleDataset(train_corpus, tokenizer)
val_dataset = SubtitleDataset(val_corpus, tokenizer)
test_dataset = SubtitleDataset(test_corpus, tokenizer)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(len(train_dataset),len(val_dataset),len(test_dataset))

print((len(train_dataset)+len(val_dataset)+len(test_dataset))*32)

# ------------------------------
# 4. Basic component implementation
# ------------------------------
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding, adds position information to input sequence, adapted to [batch_size, seq_len, d_model] order"""
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)  
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: shape [batch_size, seq_len, embedding_dim]
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
        
class MultiHeadAttention(nn.Module):
    """Multi-head attention implementation"""
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_head == 0
        self.d_head = d_model // n_head
        self.n_head = n_head
        
        # QKV projection matrices
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        # Output projection
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = q.size(0)
        
        # Project and split into multiple heads [batch_size, seq_len, n_head, d_head]
        q = self.w_q(q).view(batch_size, -1, self.n_head, self.d_head).transpose(1, 2)
        k = self.w_k(k).view(batch_size, -1, self.n_head, self.d_head).transpose(1, 2)
        v = self.w_v(v).view(batch_size, -1, self.n_head, self.d_head).transpose(1, 2)
        
        # Calculate attention scores [batch_size, n_head, seq_len, seq_len]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        
        # Apply mask (lower triangular mask, prevents seeing future tokens)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        # softmax + dropout
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        
        # Calculate output
        output = torch.matmul(attn_probs, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.n_head * self.d_head)
        output = self.w_o(output)
        
        return output, attn_probs
        
class FeedForward(nn.Module):
    """Feed-forward network"""
    def __init__(self, d_model: int, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(self.gelu(self.w_1(x))))
        
class DecoderLayer(nn.Module):
    """Transformer decoder layer"""
    def __init__(self, d_model: int, n_head: int, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_head, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Self-attention sub-layer (Pre-Norm structure)
        attn_out, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), mask)
        x = x + self.dropout1(attn_out)
        
        # Feed-forward network sub-layer
        ffn_out = self.ffn(self.norm2(x))
        x = x + self.dropout2(ffn_out)
        
        return x
# ------------------------------
# 5. Complete GPT model implementation
# ------------------------------
class CustomGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int = 8192,
        d_model: int = 512,
        n_layer: int = 6,
        n_head: int = 8,
        d_ff: int = 2048,
        max_len: int = 512,
        dropout: float = 0.1,
        pad_token_id: int = 0
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        
        # Embedding layer
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # Decoder layer stack
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_head, d_ff, dropout)
            for _ in range(n_layer)
        ])
        
        # Final layer normalization
        self.final_norm = nn.LayerNorm(d_model)
        
        # Language model head (maps to vocabulary size)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Weight sharing: Embedding layer and output head share weights to reduce parameter count
        self.token_embedding.weight = self.lm_head.weight
        
        # Initialize parameters
        self._init_weights()
        
        # Lower triangular mask, prevents model from seeing future tokens, adapted to [batch_size, seq_len, d_model] format
        self.register_buffer("mask", torch.tril(torch.ones(1, 1, max_len, max_len)).bool())
        
    def _init_weights(self):
        """Parameter initialization"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        
    def forward(self, x: torch.Tensor, return_loss: bool = False, labels: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x: Input sequence, shape [batch_size, seq_len]
            return_loss: Whether to return loss
            labels: Label sequence, shifted right by one position from x, shape [batch_size, seq_len]
        """
        batch_size, seq_len = x.size()
        
        # Embedding + positional encoding, maintain [batch_size, seq_len, d_model] order
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        
        # Decoder forward propagation
        mask = self.mask[:, :, :seq_len, :seq_len]  # Crop to current sequence length
        for layer in self.decoder_layers:
            x = layer(x, mask=mask)
        
        # Final normalization
        x = self.final_norm(x)
        
        # Language model head output
        logits = self.lm_head(x)
        
        # Calculate loss (if needed)
        loss = None
        if return_loss and labels is not None:
            # Ignore loss from pad tokens
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=self.pad_token_id
            )
        
        return logits, loss
# ------------------------------
# 6. Training pipeline implementation
# ------------------------------
class GPTTrainer:
    def __init__(
        self,
        model: CustomGPT,
        train_loader: DataLoader,
        val_loader: DataLoader,
        tokenizer,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        lr: float = 5e-5,
        warmup_steps: int = 1000,
        save_dir: str = "./checkpoints"
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer = tokenizer
        self.device = device
        self.save_dir = save_dir
        self.warmup_steps = warmup_steps
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        
        # Learning rate scheduler (cosine annealing + warmup)
        total_steps = len(train_loader) * 100  # Assume maximum 100 training epochs
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=1e-6
        )
        
        # Training state
        self.global_step = 0
        self.best_val_ppl = float('inf')
        
        # Test prompts
        self.test_prompts = [
            "<BOS>Hey Alan,",
            "<BOS>I'm hungry,",
            "<BOS>You know what's the best part of being rich?",
            "<BOS>I think I have a date tonight,"
        ]
        
        os.makedirs(save_dir, exist_ok=True)
    
    def _warmup_step(self):
        """Learning rate warmup"""
        if self.global_step < self.warmup_steps:
            lr_scale = min(1.0, float(self.global_step + 1) / float(self.warmup_steps))
            for pg in self.optimizer.param_groups:
                pg['lr'] = lr_scale * 5e-5
    
    def train_epoch(self, epoch: int) -> float:
        """Train one epoch"""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} Train")
        for batch in pbar:
            self.global_step += 1
            self._warmup_step()
            
            x, y = batch
            x = x.to(self.device)
            y = y.to(self.device)
            
            self.optimizer.zero_grad()
            _, loss = self.model(x, return_loss=True, labels=y)
            
            loss.backward()
            # Gradient clipping to prevent gradient explosion
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            if self.global_step >= self.warmup_steps:
                self.scheduler.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}"})
            
            # Print every 100 steps
            if self.global_step % 100 == 0:
                avg_loss = total_loss / self.global_step
                print(f"Step {self.global_step}, Avg Loss: {avg_loss:.4f}, Perplexity: {math.exp(avg_loss):.2f}")
        
        avg_loss = total_loss / len(self.train_loader)
        avg_ppl = math.exp(avg_loss)
        return avg_loss, avg_ppl
    
    @torch.no_grad()
    def val_epoch(self, epoch: int) -> tuple[float, float]:
        """Validate one epoch"""
        self.model.eval()
        total_loss = 0.0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} Val")
        for batch in pbar:
            x, y = batch
            x = x.to(self.device)
            y = y.to(self.device)
            
            _, loss = self.model(x, return_loss=True, labels=y)
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_loss = total_loss / len(self.val_loader)
        avg_ppl = math.exp(avg_loss)
        return avg_loss, avg_ppl
    
    @torch.no_grad()
    def generate_test(self) -> None:
        """Test generation effect"""
        print("\n" + "="*50)
        print("Generation test results:")
        print("="*50)
        
        self.model.eval()
        for prompt in self.test_prompts:
            # Encode prompt
            encoding = self.tokenizer.encode(prompt)
            input_ids = torch.tensor([encoding.ids], dtype=torch.long).to(self.device)
            seq_len = input_ids.size(1)
        
            # Generate token by token
            for _ in range(100):
                logits, _ = self.model(input_ids)
                next_token_logits = logits[:, -1, :] / 0.1  # temperature=0.7 -> 0.1
                next_token_probs = F.softmax(next_token_logits, dim=-1)
                
                # top-p sampling
                sorted_probs, sorted_indices = torch.sort(next_token_probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                top_p_mask = cumulative_probs <= 0.3 # 0.9 -> 0.3
                top_p_mask[..., 1:] = top_p_mask[..., :-1].clone()
                top_p_mask[..., 0] = True
                sorted_probs[~top_p_mask] = 0.0
                sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
                next_token_idx = torch.multinomial(sorted_probs, num_samples=1)
                next_token = sorted_indices.gather(1, next_token_idx)
                
                # Stop generation when encountering EOS
                if next_token.item() == 2:  # <EOS> id=2
                    break
                
                input_ids = torch.cat([input_ids, next_token], dim=1)
                
                # Stop when exceeding maximum length
                if input_ids.size(1) >= 512:
                    break
            
            generated_text = self.tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=False)
            print(f"Prompt: {prompt}")
            print(f"Generated: {generated_text}\n")
        
        print("="*50 + "\n")
    
    def save_checkpoint(self, name: str = "latest") -> None:
        """Save model checkpoint"""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "best_val_ppl": self.best_val_ppl
        }
        torch.save(checkpoint, os.path.join(self.save_dir, f"{name}_checkpoint.pt"))
        print(f"Checkpoint saved to {os.path.join(self.save_dir, f'{name}_checkpoint.pt')}")

    def load_checkpoint(self, name: str = "latest") -> tuple[int, float]:
        """
        Load model checkpoint to resume training state
        Returns: (completed training steps, best validation ppl)
        """
        checkpoint_path = os.path.join(self.save_dir, f"{name}_checkpoint.pt")
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")
        
        # Load checkpoint, automatically adapt to device
        checkpoint = torch.load(
            checkpoint_path, 
            map_location=self.device,
            weights_only=True  # Secure loading, avoid malicious code
        )
        
        # Restore core state
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        # Restore training progress
        self.global_step = checkpoint["global_step"]
        self.best_val_ppl = checkpoint["best_val_ppl"]
        self.epoch = checkpoint.get("epoch", 0)  # Compatible with older version checkpoints
        
        # Ensure model is on the correct device
        self.model = self.model.to(self.device)
        
        # Restore training mode
        if self.model.training is False:
            self.model.train()
        
        print(f"✅ Checkpoint loaded successfully!")
        print(f" - Completed training epochs: {self.epoch}")
        print(f" - Completed training steps: {self.global_step}")
        print(f" - Historical best validation PPL: {self.best_val_ppl:.2f}")
        print(f" - Load path: {checkpoint_path}")        
        return self.global_step, self.best_val_ppl

    
    def train(self, max_epochs: int = 100, early_stop_patience: int = 10) -> None:
        """Complete training process"""
        patience_counter = 0
        
        for epoch in range(max_epochs):
            print(f"\n=== Epoch {epoch+1}/{max_epochs} ===")
            
            # Training
            train_loss, train_ppl = self.train_epoch(epoch+1)
            print(f"Train | Loss: {train_loss:.4f} | Perplexity: {train_ppl:.2f}")
            
            # Validation
            val_loss, val_ppl = self.val_epoch(epoch+1)
            print(f"Val   | Loss: {val_loss:.4f} | Perplexity: {val_ppl:.2f}")
            
            # Generation test
            if (epoch + 1) % 2 == 0:
                self.generate_test()
            
            # Save best model
            if val_ppl < self.best_val_ppl:
                self.best_val_ppl = val_ppl
                patience_counter = 0
                self.save_checkpoint("best")
                print(f"New best model saved! Val Perplexity: {val_ppl:.2f}")
            else:
                patience_counter += 1
                print(f"Val Perplexity did not improve for {patience_counter} epochs")
                
                # Early stopping
                if patience_counter >= early_stop_patience:
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break
            
            # Save latest model
            self.save_checkpoint("latest")

# ------------------------------
# 7. Run
# ------------------------------
if __name__ == "__main__":
    # Load trained tokenizer
    from tokenizers import ByteLevelBPETokenizer
    tokenizer = ByteLevelBPETokenizer.from_file(
        vocab_filename="./subtitle_bpe-vocab.json",
        merges_filename="./subtitle_bpe-merges.txt"
    )
    
    # Initialize model (completely random initialization, no pre-trained weights)
    model = CustomGPT(
        vocab_size=8192,
        d_model=512,
        n_layer=6,
        n_head=8,     
        max_len=512,
        pad_token_id=0
    )
    print(f"Total model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # Initialize trainer (train_loader/val_loader use dataset built in phase 1)
    trainer = GPTTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        tokenizer=tokenizer,
        lr=5e-5,
        warmup_steps=1000
    )
    
    # Start training
    trainer.train(max_epochs=16, early_stop_patience=5)


# ------------------------------
# 8. Resume from checkpoint
# ------------------------------

# Initialize trainer
trainer = GPTTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    tokenizer=tokenizer,
    lr=5e-5,
    warmup_steps=1000
)

# Load latest checkpoint
trainer.load_checkpoint("latest")

# Continue training for 10 more Epochs
additional_epochs = 10
trainer.train(max_epochs=additional_epochs)