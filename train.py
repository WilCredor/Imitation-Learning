# Train the BC MLP on expert (state, action) with MSE. Resumes from bc_model.pth if it exists.

import os

import torch
from torch.utils.data import DataLoader, random_split

from dataset import ExpertDataset
from model import MLP

CHECKPOINT_PATH = "bc_model.pth"
VAL_FRACTION = 0.2  # 80% train, 20% val


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = ExpertDataset(data_dir="expert_data")
    n = len(dataset)
    n_val = int(n * VAL_FRACTION)
    n_train = n - n_val
    train_dataset, val_dataset = random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    model = MLP().to(device)
    if os.path.isfile(CHECKPOINT_PATH):
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
        print(f"Loaded existing weights from {CHECKPOINT_PATH}; continuing training.")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = torch.nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(  # halve lr if val loss plateaus for 10 epochs
        optimizer, mode="min", factor=0.5, patience=10
    )

    num_epochs = 200
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for states, expert_actions in train_loader:
            states = states.to(device)
            expert_actions = expert_actions.to(device)

            predicted_actions = model(states)
            loss = criterion(predicted_actions, expert_actions)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for states, expert_actions in val_loader:
                states = states.to(device)
                expert_actions = expert_actions.to(device)
                predicted_actions = model(states)
                val_loss += criterion(predicted_actions, expert_actions).item()
        model.train()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch + 1}/{num_epochs}, train_loss: {train_loss:.6f}, val_loss: {val_loss:.6f}, lr: {lr:.2e}")

    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Saved model to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
