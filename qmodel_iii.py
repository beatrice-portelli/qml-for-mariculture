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
from sklearn.neural_network import MLPClassifier
import random


N_QUBITS = 3        # N: Number of qubits per circuit
K_CIRCUITS = 10     # k: Number of random circuits
L_GATES = 20        # L: Total number of parametric gates per circuit
NUM_FEATURES = 12   # Fixed to your input size
PREPROC_DIR = "results/quantum_preprocessed"

class QFeaturesMLP(nn.Module, BaseEstimator, ClassifierMixin):
    def __init__(self, classical_model):
        super().__init__()

        # self.mlp = MLPClassifier(
        #     hidden_layer_sizes=tuple([64, 32, 16]),
        #     activation='relu',
        #     solver='adam',
        #     max_iter=3000,
        #     random_state=42
        # )
        self.mlp = classical_model
        
        # ==========================================
        # 1. CONFIGURATION
        # ==========================================
        N_QUBITS = 3        # N: Number of qubits per circuit
        K_CIRCUITS = 10     # k: Number of random circuits
        L_GATES = 20        # L: Total number of parametric gates per circuit
        NUM_FEATURES = 12   # Fixed to your input size
        PREPROC_DIR = "results/quantum_preprocessed"
        os.makedirs(PREPROC_DIR, exist_ok=True)
    
        # Create the k random architectures
        architectures = [
            self.build_random_architecture(N_QUBITS, L_GATES, NUM_FEATURES)
            for _ in range(K_CIRCUITS)
        ]
        dev = qml.device("default.qubit", wires=N_QUBITS)
    
        # Dynamically generate k QNodes
        self.qnodes = []
        for arch in architectures:
            @qml.qnode(dev, interface="numpy")
            def qnode(x, current_arch=arch):
                return self.execute_architecture(x, current_arch)
            self.qnodes.append(qnode)

    # ==========================================
    # 2. RANDOM CIRCUIT BUILDER
    # ==========================================
    def build_random_architecture(self, n_qubits, l_gates, num_features):
        """
        Generates a random architecture list.
        Guarantees the first `num_features` gates use all features sequentially.
        """
        gates = []
        
        # 1. Force the first 12 gates to use features 0 through 11
        param_indices = list(range(num_features))
        
        # 2. Fill the remaining gates randomly up to length L
        while len(param_indices) < l_gates:
            param_indices.append(random.randint(0, num_features - 1))
            
        for p_idx in param_indices:
            is_two_qubit = random.choice([True, False])
            
            if is_two_qubit:
                q1, q2 = random.sample(range(n_qubits), 2)
                # Two-qubit parametric rotations
                g = random.choice(['IsingXX', 'IsingYY', 'IsingZZ'])
                gates.append((g, [q1, q2], p_idx))
            else:
                q = random.choice(range(n_qubits))
                # Single-qubit parametric rotations
                g = random.choice(['RX', 'RY', 'RZ'])
                gates.append((g, [q], p_idx))
                
        return gates

    def execute_architecture(self, x, arch):
        """Applies the random sequence of gates to the circuit using input x."""
        for gate, wires, p_idx in arch:
            # Scale input by Pi to map across the Bloch sphere
            val = x[p_idx] * np.pi 
            
            if gate == 'RX': qml.RX(val, wires=wires[0])
            elif gate == 'RY': qml.RY(val, wires=wires[0])
            elif gate == 'RZ': qml.RZ(val, wires=wires[0])
            elif gate == 'IsingXX': qml.IsingXX(val, wires=wires)
            elif gate == 'IsingYY': qml.IsingYY(val, wires=wires)
            elif gate == 'IsingZZ': qml.IsingZZ(val, wires=wires)
            
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    def extract_quantum_features(self, X_classical):
        """
        Passes classical data through all k QNodes.
        Returns array of shape (samples, N_QUBITS * K_CIRCUITS)
        """
        X_q = []
        # print(f"Extracting {N_QUBITS * K_CIRCUITS} quantum features for {len(X_classical)} samples...")
        
        for i in range(len(X_classical)):
            xi = X_classical[i]
            sample_q_features = []
            
            for qn in self.qnodes:
                # Each qnode returns N expectation values
                exp_vals = qn(xi)
                sample_q_features.extend(exp_vals)
                
            X_q.append(sample_q_features)
            
        return np.array(X_q)
    

    def fit(self, X_train, y_train):

        X_train_np = X_train.to_numpy() # if they are pandas DataFrames
        y_train_np = y_train
        
        # print("Running quantum circuits...")
        X_train_q = self.extract_quantum_features(X_train_np)
        
        self.mlp.fit(X_train_q, y_train_np)

        

    def predict(self, X_test):

        X_test_np = X_test.to_numpy() # if they are pandas DataFrames
        
        # print("Running quantum circuits...")
        X_test_q = self.extract_quantum_features(X_test_np)
        
        preds = self.mlp.predict(X_test_q)
        return preds

    def predict_proba(self, X_test):

        X_test_np = X_test.to_numpy() # if they are pandas DataFrames
        
        # print("Running quantum circuits...")
        X_test_q = self.extract_quantum_features(X_test_np)
        
        preds = self.mlp.predict_proba(X_test_q)
        return preds
