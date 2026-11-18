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


n_qubits = 3
L = 5
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def qnode(inputs, weights):
    # Amplitude Embedding: Needs 2^n features (Classical MLP must output this)
    qml.AmplitudeEmbedding(features=inputs, wires=range(n_qubits), normalize=True)

    for l in range(L):
        # Rotations
        for q in range(n_qubits):
            qml.RZ(weights[l, q, 0], wires=q)
            qml.RY(weights[l, q, 1], wires=q)
            qml.RX(weights[l, q, 2], wires=q)
        
        # Entanglement Ring
        for q in range(n_qubits):
            qml.CNOT(wires=[q, (q + 1) % n_qubits])

    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

class CustomHybridQNN(nn.Module, BaseEstimator, ClassifierMixin):
    def __init__(self, input_dim=12, hidden_dim=32, n_qubits=5, L=3, num_classes=3, p=0.2, alpha=0.1):
        super(CustomHybridQNN, self).__init__()
        self.n_qubits = n_qubits
        self.num_classes = num_classes
        self.p = p          # Dropout probability
        self.alpha = alpha  # Softness parameter
        self.init_p = p
        
        # 1. Classical MLP (Must output 2^n_qubits for Amplitude Embedding)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2**n_qubits) 
        )
        
        # 2. Raw Trainable Quantum Weights
        # We define them as parameters so we can intercept and modify them for dropout
        self.q_weights = nn.Parameter(torch.randn(L, n_qubits, 3) * 0.1)
        
        # 3. Qubit-to-Disease Linear Mapping Parameters
        # For each class, calculate which qubits are assigned to it (round-robin)
        self.class_qubits = {
            c: [i for i in range(n_qubits) if i % num_classes == c] 
            for c in range(num_classes)
        }
        
        # Create unique weights for the assigned qubits of each class
        self.linear_weights = nn.ParameterList([
            nn.Parameter(torch.randn(len(self.class_qubits[c]))) for c in range(num_classes)
        ])
        # Unique bias per class
        self.linear_biases = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x, **kwargs):
        # 1. Classical pre-processing
        x = self.mlp(x)
        
        # 2. Soft Quantum Dropout
        if  self.p > 0:
            # Create boolean mask where True means we apply dropout
            drop_mask = torch.rand_like(self.q_weights) < self.p
            # Where mask is True, multiply by alpha; else keep weight normal (multiply by 1)
            multiplier = torch.where(drop_mask, torch.tensor(self.alpha, device=x.device), torch.tensor(1.0, device=x.device))
            active_q_weights = self.q_weights * multiplier
        else:
            active_q_weights = self.q_weights
            
        # 3. Quantum Layer Execution (Safely handling batches)
        # Using list comprehension to process batch one-by-one to avoid AmplitudeEmbedding broadcast issues
        q_outs = torch.stack([torch.stack(qnode(xi, active_q_weights)) for xi in x]).float()
        
        # 4. Custom Qubit-to-Disease mapping
        preds = []
        for c in range(self.num_classes):
            idx_c = self.class_qubits[c]         # e.g., [0, 3] for class 0 if n=5, classes=3
            exp_c = q_outs[:, idx_c]             # Extract expectations for those specific qubits
            w_c = self.linear_weights[c]         # The learnable weights 'a', 'b', etc.
            b_c = self.linear_biases[c]          # The learnable bias 'c'
            
            # Linear combination: f(a*Q_1 + b*Q_4 + c)
            linear_combination = (exp_c * w_c).sum(dim=1) + b_c
            preds.append(linear_combination)
            
        # Stack back into shape (batch_size, num_classes)
        preds = torch.stack(preds, dim=1)
        #preds = 0.5 * ((preds - self.linear_biases) / (torch.stack([w.sum() for w in self.linear_weights]) + 1e-8) + 1)
        # 5. Activation (Sigmoid for multi-label probabilities [0,1])
        #return preds
        return torch.sigmoid(preds)


    

    def fit(self, X_train, y_train):

        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.float32)

        X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

        batch_size = 16
        dataset = torch.utils.data.TensorDataset(X_train, y_train)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model = self
        
        epochs = 50
        learning_rate = 0.01
        eval_every_n_epochs = 5
        prob_drop = model.init_p
                
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        loss_fn = nn.BCELoss()

        best_test_loss = float('inf')
        patience_counter = 0

        model.train()
        
        print(f"Starting Training...")
        print(f"Mapping: {model.class_qubits}")
        
        # ==========================================
        # 4. TRAINING LOOP
        # ==========================================
        for epoch in range(1, epochs + 1):
            model.train() 
            epoch_loss = 0
            
            for batch_X, batch_y in dataloader:
                model.p = prob_drop  # Set dropout probability for training
                optimizer.zero_grad() 
                batch_X = batch_X.float()
                preds = model(batch_X)
                loss = loss_fn(preds, batch_y.float())
                loss.backward() 
                optimizer.step() 
                epoch_loss += loss.item()
        
            # Evaluation and Early Stopping phase
            if epoch % eval_every_n_epochs == 0:
                model.p = 0.0  # Disable dropout for evaluation
                model.eval() # Automatically turns off Soft Dropout
                with torch.no_grad(): 
                    all_test_preds = model(X_test)
                    test_loss = loss_fn(all_test_preds, y_test).item()
                    
                    print(f"Epoch {epoch:3d}",f"Train Loss: {epoch_loss/len(dataloader):.4f}",f"Test Loss: {test_loss:.4f}")
                    
                    # Early Stopping Check
                    if test_loss < best_test_loss*1.05:
                        best_test_loss = test_loss
                        # Save best state dict in memory
                        best_model_state = model.state_dict()
                    else:
                        print(f"--> Test loss stopped decreasing (Prev Best: {best_test_loss:.4f}). Early stopping triggered!")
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
