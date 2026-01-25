import torch
from torch.distributions import Categorical
from tqdm import tqdm
import json
import os

from .config import ModelConfig
from .data_loader import CryptoDataLoader
from .alphagpt import AlphaGPT
from .vm import StackVM
from .backtest import MemeBacktest

class AlphaEngine:
    def __init__(self):
        self.loader = CryptoDataLoader()
        self.loader.load_data()
        
        self.model = AlphaGPT().to(ModelConfig.DEVICE)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        
        self.vm = StackVM()
        self.bt = MemeBacktest()
        
        self.best_score = -float('inf')
        self.best_formula = None
        
        self.checkpoint_path = "training_checkpoint.pth"
        self.load_checkpoint()

    def save_checkpoint(self):
        """Saves the current training state to a file."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.opt.state_dict(),
            'best_score': self.best_score,
            'best_formula': self.best_formula,
        }
        torch.save(checkpoint, self.checkpoint_path)
        print(f"\n[+] Checkpoint saved to {self.checkpoint_path}")

    def load_checkpoint(self):
        """Loads training state from a file if it exists."""
        if not os.path.exists(self.checkpoint_path):
            print("[i] No checkpoint found, starting fresh training.")
            return

        checkpoint = torch.load(self.checkpoint_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.opt.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_score = checkpoint['best_score']
        self.best_formula = checkpoint['best_formula']
        print(f"[i] Loaded checkpoint from {self.checkpoint_path}. Best score so far: {self.best_score:.2f}")

    def train(self):
        print("🚀 Starting Meme Alpha Mining...")
        pbar = tqdm(range(ModelConfig.TRAIN_STEPS))
        
        try:
            for step in pbar:
                bs = ModelConfig.BATCH_SIZE
                inp = torch.zeros((bs, 1), dtype=torch.long, device=ModelConfig.DEVICE)
                
                log_probs = []
                tokens_list = []
                
                for _ in range(ModelConfig.MAX_FORMULA_LEN):
                    logits, _ = self.model(inp)
                    dist = Categorical(logits=logits)
                    action = dist.sample()
                    
                    log_probs.append(dist.log_prob(action))
                    tokens_list.append(action)
                    inp = torch.cat([inp, action.unsqueeze(1)], dim=1)
                
                seqs = torch.stack(tokens_list, dim=1)
                
                rewards = torch.zeros(bs, device=ModelConfig.DEVICE)
                
                for i in range(bs):
                    formula = seqs[i].tolist()
                    
                    res = self.vm.execute(formula, self.loader.feat_tensor)
                    
                    if res is None:
                        rewards[i] = -5.0
                        continue
                    
                    if res.std() < 1e-4:
                        rewards[i] = -2.0
                        continue
                    
                    score, ret_val = self.bt.evaluate(res, self.loader.raw_data_cache, self.loader.target_ret)
                    rewards[i] = score
                    
                    if score.item() > self.best_score:
                        self.best_score = score.item()
                        self.best_formula = formula
                        tqdm.write(f"[!] New King: Score {score:.2f} | Ret {ret_val:.2%} | Formula {formula}")
                
                # Normalize rewards
                adv = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
                
                loss = 0
                for t in range(len(log_probs)):
                    loss += -log_probs[t] * adv
                
                loss = loss.mean()
                
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                
                pbar.set_postfix({'AvgRew': rewards.mean().item()})

        except KeyboardInterrupt:
            print("\n[!] Training interrupted by user.")
        finally:
            self.save_checkpoint()
            # 保存
            if self.best_formula:
                with open("best_meme_strategy.json", "w") as f:
                    json.dump(self.best_formula, f)
                    print("[+] Best formula saved to best_meme_strategy.json")


if __name__ == "__main__":
    eng = AlphaEngine()
    eng.train()