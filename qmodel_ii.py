import os
import json
import torch
import torch.nn as nn
import pennylane as qml
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report
from sklearn.base import BaseEstimator, ClassifierMixin
from tqdm import tqdm
from copy import deepcopy

n_qubits = 3
L = 16  # 8 layers: 4 layers per upload * 2 uploads = encodes 12 features twice
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def qnode(inputs, weights):
    """
    inputs: shape (12,)
    weights: shape (L, n_qubits, 3)
    """
    for l in range(L):
        # 1. Data Re-uploading (Encoding)
        # 12 features mapped sequentially across 3 qubits.
        # Layer 0: features 0, 1, 2
        # Layer 1: features 3, 4, 5 ... etc.
        idx_0 = (l * 3 + 0) % 12
        idx_1 = (l * 3 + 1) % 12
        idx_2 = (l * 3 + 2) % 12
        
        # We multiply by pi to map the [0, 1] scaled inputs onto the Bloch sphere
        qml.RX(inputs[idx_0] * torch.pi, wires=0)
        qml.RX(inputs[idx_1] * torch.pi, wires=1)
        qml.RX(inputs[idx_2] * torch.pi, wires=2)
        
        # 2. Variational Layer
        for q in range(n_qubits):
            qml.RZ(weights[l, q, 0], wires=q)
            qml.RY(weights[l, q, 1], wires=q)
            qml.RX(weights[l, q, 2], wires=q)
        
        # 3. Entanglement Ring
        for q in range(n_qubits):
            qml.CNOT(wires=[q, (q + 1) % n_qubits])

    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

class DataReuploadingQNN(nn.Module, BaseEstimator, ClassifierMixin):
    def __init__(self, n_qubits=3, L=8, num_classes=3, p=0.2, alpha=0.1):
        super().__init__()
        self.n_qubits = n_qubits
        self.L = L
        self.num_classes = num_classes
        self.p = p          # Dropout probability
        self.init_p = p
        self.alpha = alpha  # Softness parameter
        
        # 1. Raw Trainable Quantum Weights
        # Shape: (8 layers, 3 qubits, 3 rotations)
        self.q_weights = nn.Parameter(torch.randn(L, n_qubits, 3) * 0.1)
        
        # 2. Classical Post-Processing
        # Directly map the 3 expectation values [-1, 1] to the 3 disease classes
        self.fc = nn.Linear(n_qubits, num_classes)

    def forward(self, x):
        # 1. Soft Quantum Dropout on Weights
        if self.p > 0:
            # Create boolean mask where True means we apply dropout
            drop_mask = torch.rand_like(self.q_weights) < self.p
            # Where mask is True, multiply by alpha; else keep weight normal (1.0)
            multiplier = torch.where(
                drop_mask, 
                torch.tensor(self.alpha, device=x.device), 
                torch.tensor(1.0, device=x.device)
            )
            active_q_weights = self.q_weights * multiplier
        else:
            active_q_weights = self.q_weights
            
        # 2. Quantum Layer Execution (Safely handling batches)
        # We pass the raw 12 classical features directly into the qnode
        q_outs = torch.stack([torch.stack(qnode(xi, active_q_weights)) for xi in x]).float()
        
        # 3. Classical Post-Processing
        logits = self.fc(q_outs)
        
        # 4. Activation (Sigmoid for multi-label probabilities [0,1])
        return torch.sigmoid(logits)


    

    def fit(self, X_train, y_train):

        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.float32)

        X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

        batch_size = 16
        dataset = torch.utils.data.TensorDataset(X_train, y_train)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # -----------------------------------------------

        model = self
        
        epochs = 100
        learning_rate = 0.01
        eval_every_n_epochs = 5
        prob_drop = model.init_p
                
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        loss_fn = nn.BCELoss()

        best_test_loss = float('inf')
        patience_counter = 0
        patience_limit = 3 # Stop after 3 consecutive failed evaluations

        model.train()
        
        # Initialize best state to starting weights to prevent unbound errors
        best_model_state = deepcopy(model.state_dict())
        
        print(f"Starting Training...")
        
        
        
        # ==========================================
        # 4. TRAINING LOOP
        # ==========================================
        for epoch in tqdm(range(1, epochs + 1)):
            model.train() 
            epoch_loss = 0
            
            # Enable dropout for training
            model.p = prob_drop 
            
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad() 
                
                preds = model(batch_X)
                loss = loss_fn(preds, batch_y)
                loss.backward() 
                optimizer.step() 
                
                epoch_loss += loss.item()
        
            # Evaluation and Early Stopping phase
            if epoch % eval_every_n_epochs == 0:
                model.eval() 
                model.p = 0.0  # Disable soft dropout for evaluation
                
                with torch.no_grad(): 
                    all_test_preds = model(X_test)
                    test_loss = loss_fn(all_test_preds, y_test).item()
                    
                    print(f"Epoch {epoch:3d} | Train Loss: {epoch_loss/len(dataloader):.4f} | Test Loss: {test_loss:.4f}")
                    
                    # Early Stopping Check (Strictly less than best loss)
                    if test_loss < best_test_loss:
                        best_test_loss = test_loss
                        best_model_state = deepcopy(model.state_dict())
                        patience_counter = 0 # Reset patience
                    else:
                        patience_counter += 1
                        print(f"--> No improvement. Patience: {patience_counter}/{patience_limit}")
                        
                        if patience_counter >= patience_limit:
                            print(f"--> Early stopping triggered! Best Test Loss was {best_test_loss:.4f}")
                            break
        
        # Restore the best weights before final saving/evaluation
        model.load_state_dict(best_model_state)


    def predict(self, X_test):

        model = self
        model.p = 0.0  # Disable dropout for evaluation
        model.eval()

        X_test = torch.tensor(X_test, dtype=torch.float32)
        
        with torch.no_grad():
            preds = model(X_test)
            preds = (preds >= 0.5).int().numpy()
            return preds
