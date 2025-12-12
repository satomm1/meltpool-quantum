import torch
import torch.nn as nn

def save_model(model: nn.Module, path: str):
    torch.save(model.state_dict(), path)
    print(f"Model {model.__class__.__name__} saved to {path}")

def load_model(model: nn.Module, path: str):
    try:
        model.load_state_dict(torch.load(path))
    except Exception as e:
        print("\033[91mError loading model:", e)
        print("Model will be initialized randomly.\033[0m")
        return
    print(f"Model {model.__class__.__name__} loaded from {path}")