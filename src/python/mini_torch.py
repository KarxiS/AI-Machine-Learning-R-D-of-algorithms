#   Project name:   Druhý projekt SUI 2024/25
#   Assigned by:    Ing. Karel Beneš
#   File name:      mini_torch.py
#   Description:    minimalistic library for working with neural networks
#   Authors:        xsugark00  
import numpy as np

class Tensor:
    def __init__(self, value, _prev=(),back_op=None):
        self.value = value
        self.grad = np.zeros_like(value)
        self.back_op = back_op
        self._prev = _prev
        self._visited=False

    def __str__(self):
        str_val = str(self.value)
        str_val = '\t' + '\n\t'.join(str_val.split('\n'))
        str_bwd = str(self.back_op.__class__.__name__)
        return 'Tensor(\n' + str_val + '\n\tbwd: ' + str_bwd + '\n)'

    @property
    def shape(self):
        return self.value.shape

    # start the back propagation process of tensors #
    def backward(self, deltas=None):
        if deltas is not None:
            assert deltas.shape == self.value.shape, f'Expected gradient with shape {self.value.shape}, got {deltas.shape}'
            self.grad = deltas
        else:
            if self.shape != tuple() and np.prod(self.shape) != 1:
                raise ValueError(f'Can only backpropagate a scalar, got shape {self.shape}')

            if self.back_op is None:
                raise ValueError(f'Cannot start backpropagation from a leaf!')

            self.grad = np.ones_like(self.value)
        self._backward()

    # recursive propagation of tensors #
    def _backward(self):
        if self._visited:
            return
        self._visited = True

        if self.back_op:
            self.back_op()
        for child in self._prev:
            child._backward()

# tensor SUM #
def sui_sum(tensor):
    resultVal = (np.array([[np.sum(tensor.value)]]))
    result = Tensor(resultVal, (tensor,))

    def _backward():
        tensor.grad += result.grad * np.ones_like(tensor.value)

    result.back_op = _backward
    return result

# tensor ADD #
def add(a, b):
    resultVal = a.value + b.value
    result = Tensor(resultVal,(a,b))

    def _backward():
        a.grad += result.grad
        b.grad += result.grad

    result.back_op=_backward
    return result

# tensor SUB #
def subtract(a, b):
    resultVal = a.value - b.value
    result = Tensor(resultVal,(a,b))
    def _backward():
        a.grad += result.grad
        b.grad -= result.grad

    result.back_op = _backward
    return result

# tensor MUL #
def multiply(a, b):
    resultVal = a.value * b.value
    result = Tensor(resultVal,(a,b))

    def _backward():
        a.grad += result.grad * b.value
        b.grad += result.grad * a.value

    result.back_op = _backward
    return result

# tensor ReLU #
def relu(tensor):
    resultVal = np.maximum(0, tensor.value)
    result = Tensor(resultVal, _prev=(tensor,))

    def _backward():
        grad = result.grad.copy()
        # set gradients with negative values to 0 # 
        tensor.grad[tensor.value <= 0] = 0
        # set gradient's negative values to 0 #
        grad[tensor.value <= 0] = 0
        tensor.grad += grad

    result.back_op = _backward
    return result

# tensor DOT #
def dot_product(a, b):
    resultVal = np.dot(a.value, b.value)
    result = Tensor(resultVal,(a, b))

    # careful - order of operations matter #
    # https://web.eecs.umich.edu/~justincj/teaching/eecs442/notes/linear-backprop.html #
    def _backward():
        # grad * b^T #
        a.grad += np.dot(result.grad, b.value.T)
        # b^T * grad #
        b.grad += np.dot(a.value.T, result.grad)

    result.back_op = _backward
    return result