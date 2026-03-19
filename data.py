import numpy as np
import iisignature

from torch_geometric.datasets import TUDataset
from torch_geometric.utils import to_dense_adj


# MUTAG dataset class
class MUTAGDataset():
    def __init__(self, name, sig_order=4, exclude_dc=False,root="data/TUDataset"):
        self.dataset = TUDataset(root=root, name=name, use_node_attr=True)
        self.adjacency_matrices = []
        self.sig_order = sig_order
        self.exclude_dc = exclude_dc
        self.name = name

    # Load the graph signals and their corresponding labels
    def load_signals(self):
        X, y = [], []
        for data in self.dataset:
            if self.name == "PROTEINS":
                index = data.x.numpy()[:, 0]
            else:
                # Get the index per node where the corresponding label is 1
                index = np.argmax(data.x.numpy()[:, :], axis=1)
            X.append(np.array(index, dtype=np.float32))
            y.append(data.y.item())
        return X, y

    # Load the data, adjacency matrices
    def load_adjecency(self):
        for data in self.dataset:
            adj = to_dense_adj(data.edge_index)[0].numpy()
            self.adjacency_matrices.append(adj)
        return self.adjacency_matrices

    # Compute the laplacian of each graph
    def compute_laplacians(self):
        laplacians = []
        for adj in self.load_adjecency():
            deg = np.sum(adj, axis=1)
            L = np.diag(deg) - adj
            laplacians.append(L)
        return laplacians
    
    # Compute the graph Fourier transform of each graph signal
    def compute_gft(self):
        laplacians = self.compute_laplacians()
        gft_signals = []
        eigenvalues_list = []
        for L, x in zip(laplacians, self.load_signals()[0]):
            eigenvalues, eigenvectors = np.linalg.eigh(L)
            gft = eigenvectors.T @ x
            # Optionally exclude the DC component (the first eigenvalue/eigenvector) from the GFT
            if self.exclude_dc:
                gft = gft[1:]
                eigenvalues = eigenvalues[1:]
            gft_signals.append(gft)
            eigenvalues_list.append(eigenvalues)
        return gft_signals, eigenvalues_list
    
    # Compute the signature transform of the GFT
    def compute_signature(self):
        gft_signals, eigenvalues_list = self.compute_gft()
        signatures = []
        for gft, eigenvalues in zip(gft_signals, eigenvalues_list):
            time_indices = np.arange(len(gft)) / len(gft)  # Normalize time indices to [0, 1]
            augmented_signal = np.stack((gft, time_indices), axis=0)
            signature = iisignature.sig(augmented_signal.T, self.sig_order)
            signatures.append(signature)
        return signatures
    
    # Load the data as a tuple of (signature, labels)
    def load_data(self):
        signatures = self.compute_signature()
        labels = self.load_signals()[1]
        return np.array(signatures), np.array(labels)