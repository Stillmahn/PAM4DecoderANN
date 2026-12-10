import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import config
from src.metrics import calculate_ber

def train_mlp(model, X_train, y_train, X_val, y_val):

    #ensure that the targets have the same dimensions as the MLP outputs
    y_train = y_train.float().reshape(-1, 1)
    y_val = y_val.float().reshape(-1, 1)
    train_dataset = TensorDataset(X_train, y_train)

    #create batches
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True
    )
    #training error
    criterion = nn.MSELoss()
    #give Adam parameters and congigure learning reate
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE
    )
    #TRAIN
    train_history = []
    val_history = []
    ber_history = []
    for epoch in range(config.MAX_EPOCHS):
        model.train()
        for X_batch, y_batch in train_loader: #repeat for every batch in epocs

            optimizer.zero_grad()
            prediction = model(X_batch) #compute based on current weights
            loss = criterion(prediction, y_batch) #error between compute and real
            loss.backward()#back-propogate error
            optimizer.step()#adam weight update

        model.eval()

        with torch.no_grad(): #dont calculate gradients
            train_pred = model(X_train) #try model against trainig data
            val_pred = model(X_val)#try model with validation set
            train_loss = criterion(train_pred, y_train).item() #MSE of trianing data
            val_loss = criterion(val_pred, y_val).item() #MSE of validation data
            val_ber = calculate_ber(y_val, val_pred)
        train_history.append(train_loss)
        val_history.append(val_loss)
        ber_history.append(val_ber)
        print(
            f"Epoch {epoch + 1}: "
            f"Training MSE = {train_loss:.6f}, "
            f"Validation MSE = {val_loss:.6f}"
            f"Validation BER = {val_ber:.6f}"
        )

    return train_history, val_history, ber_history