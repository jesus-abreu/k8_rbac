# ==============================================================
# RBAC AUTOENCODER TRAINING MODULE (ROBUST & CLEAN)
# ==============================================================

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def train_autoencoder(
    model,
    X_train,
    X_val,
    device,
    batch_size=32,
    lr=1e-3,
    weight_decay=1e-4,
    epochs=50,
    patience=6,
    model_dir="models",
    model_name="rbac_autoencoder_best.pt"
):
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, model_name)
    
    # ----------------------------------------------------------
    # Move model to device
    # ----------------------------------------------------------
    
    model = model.to(device)
    
    # ----------------------------------------------------------
    # Datasets
    # ----------------------------------------------------------
    
    train_dataset = TensorDataset(X_train)
    val_dataset   = TensorDataset(X_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # ----------------------------------------------------------
    # Optimizer / Loss
    # ----------------------------------------------------------
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    
    criterion = nn.MSELoss()
    
    # ----------------------------------------------------------
    # Detect architecture metadata automatically
    # ----------------------------------------------------------
    
    input_size = X_train.shape[1]
    
    model.eval()
    with torch.no_grad():
    
        sample = X_train[:1].to(device)
    
        # Try to obtain latent representation
        if hasattr(model, "encoder"):
            latent = model.encoder(sample)
        else:
            # fallback: assume first layer reduces dimension
            latent = model(sample)
    
        latent_dim = latent.view(latent.size(0), -1).shape[1]
    
    print("Input size:", input_size)
    print("Detected latent dimension:", latent_dim)
    print("Training device:", device)
    
    # ----------------------------------------------------------
    # Training variables
    # ----------------------------------------------------------
    
    train_loss_hist = []
    val_loss_hist = []
    
    best_val_loss = float("inf")
    epochs_no_improve = 0
    
    # ==========================================================
    # TRAINING LOOP
    # ==========================================================
    
    for epoch in range(1, epochs + 1):
    
        model.train()
        train_loss = 0
    
        for (xb,) in train_loader:
    
            xb = xb.to(device)
    
            reconstructed = model(xb)
    
            loss = criterion(reconstructed, xb)
    
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
            train_loss += loss.item() * xb.size(0)
    
        train_loss /= len(train_loader.dataset)
    
        # ------------------------------------------------------
        # Validation
        # ------------------------------------------------------
    
        model.eval()
        val_loss = 0
    
        with torch.no_grad():
    
            for (xb,) in val_loader:
    
                xb = xb.to(device)
    
                reconstructed = model(xb)
    
                loss = criterion(reconstructed, xb)
    
                val_loss += loss.item() * xb.size(0)
    
        val_loss /= len(val_loader.dataset)
    
        train_loss_hist.append(train_loss)
        val_loss_hist.append(val_loss)
    
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss={train_loss:.6f} | "
            f"Val Loss={val_loss:.6f}"
        )
    
        # ------------------------------------------------------
        # Early stopping
        # ------------------------------------------------------
    
        if val_loss < best_val_loss:
    
            best_val_loss = val_loss
            epochs_no_improve = 0
    
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": input_size,
                    "latent_dim": latent_dim,
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                model_path,
            )
    
            print("💾 Saved best model →", model_path)
    
        else:
    
            epochs_no_improve += 1
    
            if epochs_no_improve >= patience:
                print("\n⏹ Early stopping triggered")
                break
    
    # ----------------------------------------------------------
    # Restore best model
    # ----------------------------------------------------------
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    print("\n✅ Autoencoder training complete")
    print("Best model stored at:", model_path)
    
    return model, train_loss_hist, val_loss_hist

