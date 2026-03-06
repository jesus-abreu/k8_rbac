#4️⃣ Reconstruction Error (Anomaly Score)
import torch

def compute_reconstruction_error(model, X):

    model.eval()

    with torch.no_grad():

        reconstructed = model(X)

        error = torch.mean((X - reconstructed) ** 2, dim=1).cpu()
        print("Reconstruction error sample:")
        print(error[:10])
    return error

