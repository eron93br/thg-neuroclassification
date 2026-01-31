import numpy as np
import pandas as pd
import math
import numpy as np
import networkx as nx

from scipy.fft import fft, fft2, ifft, ifft2

def t_decomposition(A):

    A_shape = A.shape

    M = len(A.shape)

    N3 = A_shape[-1]

    eigenvalues_hat = np.zeros(A_shape, dtype=complex)
    eigenvectors_hat = np.zeros(A_shape, dtype=complex)

    if M == 3:
        A_hat = fft(A)
    if M == 4:
        A_hat = fft2(A)

    for k in range(N3):
        if M == 3:
            eigenvalues_vec, eigenvectors_hat[:, :, k] = np.linalg.eig(A_hat[:, :, k])
            eigenvalues_hat[:, :, k] = np.diag(eigenvalues_vec)
        if M == 4:
            eigenvalues_vec, eigenvectors_hat[:, :, k, k] = np.linalg.eig(
                A_hat[:, :, k, k]
            )
            eigenvalues_hat[:, :, k, k] = np.diag(eigenvalues_vec)

    if M == 3:
        eigenvalues = ifft(eigenvalues_hat)
        eigenvectors = ifft(eigenvectors_hat)
    if M == 4:
        eigenvalues = ifft2(eigenvalues_hat)
        eigenvectors = ifft2(eigenvectors_hat)

    return (eigenvalues, eigenvectors)

def t_expand(X):

    N, N = X.shape
    X_expand = np.zeros((N, 1, N))

    X_expand[:, 0, :] = X

    return X_expand


# Funcao Auxiliar para calcular tensor simetrico
def sym_order(A, i):
    """
    Apply the symmetric operation to the ith dimension.
    """
    Ashape = A.shape
    first_0 = np.zeros(Ashape[:i] + (1,) + Ashape[i + 1 :])
    reverse_A = np.flip(A, i)
    A_order = 1 / 2 * np.concatenate((first_0, A, reverse_A), axis=i)
    return A_order


# Funcao para calcular tensor simetrico
def symmetrize_tensor(A):
    """
    Take a p-order tensor (n x n x n_3 x ...... x n_p) as input, modify it to be its symmetric version with
    dimension (n x n x (2n_3 + 1) x ...... x (2n_p +1)). The symmetric() operation should be applied to each
    order of the tensor.
    """
    p = len(A.shape)
    for i in range(2, p):
        A = sym_order(A, i)  # apply to each dimension from 3 to p
    return A


# INVERSAS 1


# Função auxiliar para desfazer a simetrização de uma dimensão específica
def unsym_order(A, i):
    """
    Reverse the symmetric operation on the ith dimension.

    Parameters:
        A (np.ndarray): Symmetrized tensor.
        i (int): Dimension to unsymmetrize.

    Returns:
        np.ndarray: Tensor with the ith dimension unsymmetrized.
    """
    # Determine the size of the original dimension
    n = (A.shape[i] - 1) // 2

    # Extract the original part of the dimension
    A_unsym = A.take(indices=range(1, n + 1), axis=i)
    return A_unsym


# Função principal para desfazer a simetrização
def unsymmetrize_tensor(A):
    """
    Reverse the symmetrization of a p-order tensor.

    Parameters:
        A (np.ndarray): Symmetrized tensor.

    Returns:
        np.ndarray: Unsymmetrized tensor with original dimensions.
    """
    p = len(A.shape)
    for i in range(p - 1, 1, -1):  # Reverte de p-1 para 2
        A = unsym_order(A, i)  # Aplica a operação reversa em cada dimensão de 3 a p
    return A


def t_contract(X_expand):
    """
    Reverse the t_expand operation.

    Parameters:
        X_expand (np.ndarray): Tensor with shape (N, 1, N).

    Returns:
        np.ndarray: Original 2D array with shape (N, N).
    """
    # Extract the matrix from the expanded tensor
    X = X_expand[:, 0, :]
    return X


def inverse_tensor_signal_1d(matrix):
    """
    Reverse the tensor_signal_1d operation.

    Parameters:
        matrix (np.ndarray): Matrix created by np.outer(s, s), shape (N, N).

    Returns:
        np.ndarray: Original vector (1D array) used to create the matrix.
    """
    # Extract the diagonal of the matrix (this matches the original vector)
    original_vector = np.sqrt(np.diag(matrix))
    return original_vector


def linear_transform(tensor, transform):
    """
    Apply a linear transform to the tensor along the last axis.
    """
    if callable(transform["L"]):
        return transform["L"](tensor, axis=2)
    else:
        # Matrix-based transform
        return np.einsum("ijk,kl->ijl", tensor, transform["L"])


def inverse_linear_transform(tensor, transform):
    """
    Apply the inverse linear transform to the tensor along the last axis.
    """
    if callable(transform["inverseL"]):
        return transform["inverseL"](tensor, axis=2)
    else:
        # Matrix-based inverse transform
        return np.einsum("ijk,kl->ijl", tensor, transform["inverseL"])


def tprod(A, B, transform=None):
    """
    Compute the tensor-tensor product of two 3D tensors A and B under a linear transform.

    Parameters:
        A (np.ndarray): A 3D tensor of shape (n1, n2, n3).
        B (np.ndarray): A 3D tensor of shape (n2, m2, n3).
        transform (dict, optional): A dictionary defining the linear transform with the following keys:
            - 'L': The linear transform, either a function (e.g., np.fft.fft) or an invertible matrix.
            - 'inverseL': The inverse linear transform, either a function (e.g., np.fft.ifft) or the inverse of 'L'.
            - 'l': A constant indicating whether the property L'*L=L*L'=l*I holds (l > 0 if true, < 0 otherwise).
              Defaults to FFT-based transform.

    Returns:
        np.ndarray: A 3D tensor of shape (n1, m2, n3) resulting from the tensor-tensor product.
    """
    n1, n2, n3 = A.shape
    m1, m2, m3 = B.shape

    # Ensure dimensions agree
    if n2 != m1 or n3 != m3:
        raise ValueError("Inner tensor dimensions must agree.")

    # Default to FFT transform if not provided
    if transform is None:
        transform = {"L": np.fft.fft, "inverseL": np.fft.ifft, "l": n3}

    # Prepare the output tensor
    C = np.zeros((n1, m2, n3), dtype=np.complex128)

    if transform["L"] == np.fft.fft:
        # Efficient computation for FFT transform
        A_transformed = np.fft.fft(A, axis=2)
        B_transformed = np.fft.fft(B, axis=2)
        half_n3 = (n3 + 1) // 2

        # Compute tensor product for positive frequencies
        for i in range(half_n3):
            C[:, :, i] = np.dot(A_transformed[:, :, i], B_transformed[:, :, i])

        # Handle conjugate symmetry for real tensors
        for i in range(half_n3, n3):
            C[:, :, i] = np.conj(C[:, :, n3 - i])

        # Inverse FFT to get the result
        C = np.fft.ifft(C, axis=2)

    else:
        # Other transforms (general case)
        A_transformed = linear_transform(A, transform)
        B_transformed = linear_transform(B, transform)

        for i in range(n3):
            C[:, :, i] = np.dot(A_transformed[:, :, i], B_transformed[:, :, i])

        C = inverse_linear_transform(C, transform)

    return C.real  # Return the real part if the input tensors are real


def tensor_signal_1d(s, M):
    """ """
    s = np.array(s)
    return np.outer(s, s)


# Definition 9 (Hypergraph Signal from One Dimensional Signal) [SET SIGNAL]
def tensor_signal_set(s, M):
    N = len(s)
    s = np.array(s)
    s_t = s
    for _ in range(M - 2):
        s_t = np.tensordot(s_t, s, axes=0)
        s_tensor = np.zeros([N] + [1] + [N] * (s_t.ndim - 1))
        s_tensor[:, 0, ...] = s_t


# Função auxiliar para desfazer a simetrização de uma dimensão específica
def unsym_order(A, i):
    """
    Reverse the symmetric operation on the ith dimension.

    Parameters:
        A (np.ndarray): Symmetrized tensor.
        i (int): Dimension to unsymmetrize.

    Returns:
        np.ndarray: Tensor with the ith dimension unsymmetrized.
    """
    # Determine the size of the original dimension
    n = (A.shape[i] - 1) // 2

    # Extract the original part of the dimension
    A_unsym = A.take(indices=range(1, n + 1), axis=i)
    return A_unsym


# Função auxiliar para desfazer a simetrização
def unsymmetrize_tensor(A):
    """
    Reverse the symmetrization of a p-order tensor.

    Parameters:
        A (np.ndarray): Symmetrized tensor.

    Returns:
        np.ndarray: Unsymmetrized tensor with original dimensions.
    """
    p = len(A.shape)
    for i in range(p - 1, 1, -1):  # Reverte de p-1 para 2
        A = unsym_order(A, i)  # Aplica a operação reversa em cada dimensão de 3 a p
    return A


# Função auxiliar para reverter o t_expand
def t_contract(X_expand):
    """
    Reverse the t_expand operation.

    Parameters:
        X_expand (np.ndarray): Tensor with shape (N, 1, N).

    Returns:
        np.ndarray: Original 2D array with shape (N, N).
    """
    # Extract the matrix from the expanded tensor
    X = X_expand[:, 0, :]
    return X


# Função auxiliar para reveter o tensor signal para sinal 1-d discreto
def inverse_tensor_signal_1d(matrix):
    """
    Reverse the tensor_signal_1d operation.

    Parameters:
        matrix (np.ndarray): Matrix created by np.outer(s, s), shape (N, N).

    Returns:
        np.ndarray: Original vector (1D array) used to create the matrix.
    """
    # Extract the diagonal of the matrix (this matches the original vector)
    original_vector = np.sqrt(np.diag(matrix))
    return original_vector